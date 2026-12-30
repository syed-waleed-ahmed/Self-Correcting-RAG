"""What the evaluation scripts that spend LLM quota have in common.

Each of them keeps its finished results in a checkpoint file and stops cleanly when a
daily limit is reached; the same command continues there later. Model replies and the
number of requests spent are kept in ``--state``, a directory outside the repository: a
request that was already answered is never sent again.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections.abc import Callable, Sequence
from dataclasses import replace
from math import comb
from pathlib import Path
from typing import Any

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import scrag.ingest  # noqa: E402
from scrag.config import Settings  # noqa: E402
from scrag.container import Container  # noqa: E402
from scrag.evaluation_runs import (  # noqa: E402
    Limits,
    PacedClient,
    ReplyStore,
    SetupChangedError,
    Spent,
    UsageLog,
)
from scrag.llm.client import ChatClient, OpenAICompatibleClient  # noqa: E402
from scrag.logging_config import configure_logging  # noqa: E402

RUNS = ROOT / "data" / "eval" / "runs"  # checkpoints: item ids and results, no dataset text
REPORTS = ROOT / "data" / "eval" / "reports"
# Groq's free tier has 100 requests a day per model, and the public demo needs some.
DAILY_REQUESTS = 60
# A grading model's own limits: requests and tokens a minute, and its share of 24 hours.
# This one has 3 requests and 2,000 tokens a minute, and nothing else here asks it.
_GRADER_LIMITS = {"openai/gpt-oss-safeguard-20b": (2, 1800, 80)}
# Settings that decide an answer or its evidence, and are not in answer_setup's list.
DECIDING = (
    "retrieval_mode",
    "hybrid_candidate_pool",
    "rrf_k",
    "chunk_size",
    "chunk_overlap",
    "embedding_model",
    "guardrail_mode",
    "max_self_correct_steps",
    "generator_max_tokens",
    "evaluator_max_tokens",
    "llm_reasoning_effort",
)

# The same open models on Cloudflare Workers AI, which has a free allowance of its own.
CLOUDFLARE_MODELS = {
    "qwen/qwen3.8-27b": "@cf/qwen/qwen3.8-27b",
    "openai/gpt-oss-120b": "@cf/openai/gpt-oss-120b",
    "openai/gpt-oss-20b": "@cf/openai/gpt-oss-20b",
}
_CLOUDFLARE_URL = "https://api.cloudflare.com/client/v4/accounts/{}/ai/v1"
# Groq answers without reasoning unless it is asked for; there it is on by default.
_CLOUDFLARE_EXTRA = {"qwen/qwen3.8-27b": {"chat_template_kwargs": {"enable_thinking": False}}}
_CLOUDFLARE_MAX_TOKENS = 4096  # its own default of 256 would cut answers off


def add_run_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--state", type=Path, required=True, help="directory for replies and request counts"
    )
    parser.add_argument(
        "--max-requests",
        metavar="MODEL=N",
        action="append",
        default=[],
        help=f"most requests to MODEL in 24 hours (default: {DAILY_REQUESTS} for each model)",
    )
    parser.add_argument(
        "--requests-per-minute", type=int, default=9, help="to each model (0: no limit)"
    )
    parser.add_argument(
        "--tokens-per-minute", type=int, default=7000, help="of each model (0: no limit)"
    )
    parser.add_argument(
        "--checkpoint", type=Path, help="finished results (default: data/eval/runs)"
    )
    parser.add_argument("--output", type=Path, help="the report (default: data/eval/reports)")
    parser.add_argument("--seed", type=int, default=0, help="of the sample")


def provider_settings(provider: str | None) -> dict[str, Any]:
    """For :func:`run_settings`: where the models are asked."""
    if provider is None:
        return {}
    found = {**dotenv_values(".env"), **os.environ}
    account, token = found.get("CLOUDFLARE_ACCOUNT_ID"), found.get("CLOUDFLARE_API_TOKEN")
    if not account or not token:
        sys.exit("--provider cloudflare needs CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN")
    return {"llm_api_key": token, "llm_base_url": _CLOUDFLARE_URL.format(account)}


def adapted(client: Any, base_url: str) -> Any:
    """``client`` (of this or an earlier release), changed in place if it asks Cloudflare.
    Its models keep their usual names outside, so prompts, limits and reports are the same."""
    if not base_url.startswith(_CLOUDFLARE_URL.partition("{")[0]):
        return client
    completions = client._client.chat.completions
    send = completions.create

    def create(*, model: str, **request: Any) -> Any:
        extra = {**(request.pop("extra_body", None) or {}), **_CLOUDFLARE_EXTRA.get(model, {})}
        request.setdefault("max_tokens", _CLOUDFLARE_MAX_TOKENS)
        reply = send(model=CLOUDFLARE_MODELS[model], extra_body=extra, **request)
        for choice in reply.choices or []:  # JSON can come back as an object
            if not isinstance(choice.message.content, str | None):
                choice.message.content = json.dumps(choice.message.content)
        return reply

    completions.create = create
    return client


def add_grading_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--grading-state",
        type=Path,
        metavar="DIR",
        help="where the graders' requests are counted (default: --state). The graders are always "
        "asked at the configured provider, so evaluations that run at the same time need the "
        "same directory here to stay under the graders' limits together",
    )


def run_settings(**overrides: Any) -> Settings:
    """The configured settings, but without a database, other models as a fallback, or
    retries that would not count towards the limits."""
    return Settings(database_url=None, llm_fallback_models=[], llm_max_retries=0, **overrides)


def open_client(
    args: argparse.Namespace, settings: Settings, models: set[str], replies: str
) -> PacedClient:
    configure_logging("WARNING")
    logging.getLogger("scrag.llm.client").setLevel(logging.CRITICAL)  # the paced client reports
    shares = dict.fromkeys(models, DAILY_REQUESTS)
    for option in args.max_requests:
        model, _, count = option.rpartition("=")
        if model not in models or not count.isdigit():
            sys.exit(f"--max-requests {option}: expected one of {', '.join(sorted(models))} =N")
        shares[model] = int(count)
    if not settings.llm_api_key:
        sys.exit("No LLM key configured (GROQ_API_KEY).")
    limits = Limits(
        requests_per_minute=args.requests_per_minute or None,
        tokens_per_minute=args.tokens_per_minute or None,
        daily_requests=shares,
    )
    if limits.tokens_per_minute is None:
        limits = replace(limits, output_tokens_per_minute={})
    client = PacedClient(
        adapted(
            OpenAICompatibleClient(
                api_key=settings.llm_api_key,
                base_url=settings.llm_base_url,
                timeout=settings.llm_timeout,
                max_retries=0,
                reasoning_effort=settings.llm_reasoning_effort,
            ),
            settings.llm_base_url,
        ),
        limits,
        usage=UsageLog(args.state),
        replies=ReplyStore(args.state / f"replies-{replies}.jsonl"),
    )
    for model, share in sorted(shares.items()):
        print(f"{model}: {client.usage.requests_today(model)} of {share} requests spent")
    return client


class SharedUsage(UsageLog):
    """A count that other processes add to. It reads the file before every request, so that
    evaluations that run at the same time keep under a model's limits together."""

    def _of(self, model: str) -> list[Spent]:
        path = self._path(model)
        if path is None or not path.exists():
            return super()._of(model)
        spent = []
        for line in path.read_bytes().splitlines():
            try:
                spent.append(Spent(**json.loads(line)))
            except (ValueError, TypeError):
                continue  # empty, or another process is writing it now
        return spent


def open_graders(
    args: argparse.Namespace, name: str, models: Sequence[str], effort: str
) -> dict[str, ChatClient]:
    """A paced client for each grading model, in the order given.

    They are asked at the configured provider, whatever --provider says: every evaluation
    is graded by the same models. Their requests are counted in --grading-state, and their
    replies are kept next to the others, in ``replies-NAME-grading.jsonl``.
    """
    settings = run_settings()
    if not settings.llm_api_key:
        sys.exit("No LLM key configured (GROQ_API_KEY).")
    inner = OpenAICompatibleClient(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        timeout=settings.llm_timeout,
        max_retries=0,
        reasoning_effort=dict.fromkeys(models, effort),
    )
    usage = SharedUsage(getattr(args, "grading_state", None) or args.state)
    replies = ReplyStore(args.state / f"replies-{name}-grading.jsonl")
    clients: dict[str, ChatClient] = {}
    for model in models:
        requests, tokens, share = _GRADER_LIMITS.get(model, (9, 7000, DAILY_REQUESTS))
        limits = Limits(requests, tokens, {}, {model: share})
        clients[model] = PacedClient(inner, limits, usage=usage, replies=replies)
        print(f"{model}: {usage.requests_today(model)} of {share} requests spent, for grading")
    return clients


def open_container(
    settings: Settings,
    client: ChatClient,
    documents: list[tuple[str, str]],
    package: Any = scrag,
) -> Container:
    """The whole application over an index of ``documents``, which is built when they or
    the way they are divided have changed. ``package`` can be another release of scrag."""
    container: Container = package.container.build_container(settings, chat_client=client)
    container.load_index()
    chunks = package.ingest.chunk_documents(documents, container.chunker)
    if [chunk.id for chunk in container.store.snapshot()[1]] != [chunk.id for chunk in chunks]:
        print(f"Embedding {len(chunks)} chunks of {len(documents)} documents ...", flush=True)
        vectors = package.embeddings.embed_in_batches(
            container.embedder,
            [chunk.text for chunk in chunks],
            container.store.dim,
            settings.embedding_batch_size,
        )
        container.store.replace(vectors, chunks)
        container.store.save()
    return container


def finish(report: dict[str, Any], path: Path, show: Callable[[dict[str, Any]], None]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print()
    show(report)
    print(f"\nReport: {path}")
    if report["stopped"]:
        print(f"Stopped early: {report['stopped']}. The same command continues there.")
    return 0


def guarded(main: Callable[[], int]) -> int:
    try:
        return main()
    except SetupChangedError as exc:
        print(exc, file=sys.stderr)
        return 1


def share(part: int, whole: int) -> float | None:
    return round(part / whole, 4) if whole else None


def text(value: float | None, spec: str = ".2f") -> str:
    return "n/a" if value is None else format(value, spec)


def difference(entry: dict[str, Any]) -> str:
    """ "+0.12 [-0.03, +0.27]" """
    if entry["difference"] is None:
        return "n/a"
    low, high = entry["interval_95"]
    return f"{entry['difference']:+.2f} [{low:+.2f}, {high:+.2f}]"


def sign_test(better: int, worse: int) -> float:
    """Exact and two-sided: how likely a split at least this uneven is, if neither is better."""
    differing = better + worse
    tail = sum(comb(differing, n) for n in range(min(better, worse) + 1))
    return round(min(1.0, 2 * tail / 2**differing), 4)


def exact_interval(part: int, whole: int) -> list[float]:
    """The 95% interval of a share by Clopper and Pearson, for counts too small for any
    other: the shares under which ``part`` of ``whole``, or a count further out, has a
    probability of at least 2.5%."""
    if not whole:
        return [0.0, 1.0]

    def tail(p: float, counts: range) -> float:
        return sum(comb(whole, n) * p**n * (1 - p) ** (whole - n) for n in counts)

    def turn(holds: Callable[[float], bool]) -> float:
        """The share up to which ``holds`` is true."""
        low, high = 0.0, 1.0
        for _ in range(50):
            middle = (low + high) / 2
            low, high = (middle, high) if holds(middle) else (low, middle)
        return (low + high) / 2

    lower = turn(lambda p: tail(p, range(part, whole + 1)) < 0.025) if part else 0.0
    upper = turn(lambda p: tail(p, range(part + 1)) >= 0.025) if part < whole else 1.0
    return [round(lower, 4), round(upper, 4)]
