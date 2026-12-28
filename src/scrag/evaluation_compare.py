"""Answer-quality comparison: baseline vs hybrid vs self-correcting vs agent.

Every configuration answers the same golden questions with the same models:

* ``baseline``: dense retrieval, one generation, no guardrail or self-check.
* ``hybrid``: hybrid retrieval (BM25 + dense, RRF), one generation.
* ``self_correcting``: the deployed pipeline (hybrid, guardrail, evaluate and
  correct, best attempt returned).
* ``agent``: the bounded agent workflow (plan, tools, write, verify).
* ``no_search`` (on request): ``self_correcting`` without corrective searches, as with
  ``SCRAG_MAX_CORRECTIVE_SEARCHES=0``.

Each final answer is then graded once by the same independent judge call
(the configured evaluator model, against the context that configuration used),
and checked for the golden ``answer_contains`` keywords. The judge's tokens are
measured separately from the method's own cost.

Caveats (also stated wherever results are published):
* The judge is an LLM, and the same model family that self-corrects. The
  self-correcting and agent configurations select answers using that judge, so
  its score favours them (an optimisation target, not ground truth). Keyword
  coverage is the model-independent signal.
* Free-tier quotas keep samples small; small samples give indicative numbers.

This spends real LLM quota, paced to stay under the limits per minute. With a checkpoint
file, a run that reaches a daily limit continues where it stopped (``evaluation_runs``).
"""

from __future__ import annotations

import copy
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from itertools import zip_longest
from pathlib import Path
from statistics import mean
from typing import Any

from .agents.citations import check_citations
from .agents.evaluator import declines
from .container import Container, build_retriever
from .errors import LLMError, ScragError
from .evaluation import GoldenItem, keyword_coverage
from .evaluation_runs import (
    Checkpoint,
    EvaluationStopped,
    Limits,
    PacedClient,
    asking_through,
    code_fingerprint,
    work_through,
)
from .models import RetrievedChunk
from .orchestration.workflow import collect_evidence
from .usage import UsageLedger, track_usage

CONFIGS = ("baseline", "hybrid", "self_correcting", "agent")
ALL_CONFIGS = (*CONFIGS, "no_search")


def stratified(items: list[GoldenItem], n: int) -> list[GoldenItem]:
    """A deterministic sample of ``n`` items: evenly spaced within each question
    kind, kinds interleaved, so a small run still covers lexical and semantic."""
    if n <= 0 or n >= len(items):
        return list(items)
    by_kind: dict[str, list[GoldenItem]] = {}
    for item in items:
        by_kind.setdefault(item.kind, []).append(item)
    share = -(-n // len(by_kind))  # ceil
    while sum(min(share, len(group)) for group in by_kind.values()) < n:
        share += 1  # a kind with few questions leaves its places to the others
    picks = []
    for group in by_kind.values():
        size = min(share, len(group))
        picks.append([group[i * len(group) // size] for i in range(size)])
    return [item for row in zip_longest(*picks) for item in row if item is not None][:n]


@dataclass
class Answered:
    """One configuration's answer to a question, and what it was written from."""

    answer: str
    context: list[RetrievedChunk]  # what the model was given
    found_first: list[RetrievedChunk]  # by the first search, before any correction
    found: list[RetrievedChunk]  # by all searches
    searches: int = 1
    attempts: int = 1
    status: str | None = None  # the pipeline's own verdict


def answer_with(container: Container, config: str, question: str, top_k: int) -> Answered:
    """Answer ``question`` with one configuration."""
    pipeline = container.pipeline
    assert pipeline is not None
    if config in ("baseline", "hybrid"):
        retriever = build_retriever(
            container.settings,
            container.embedder,
            container.store,
            mode="dense" if config == "baseline" else "hybrid",
            reranker=container.reranker,
        )
        chunks = retriever.retrieve(question, top_k)
        reply = pipeline.generator.generate(question, chunks)
        return Answered(check_citations(reply, len(chunks))[0], chunks, chunks, chunks)
    if config in ("self_correcting", "no_search"):
        if config == "no_search":
            pipeline = copy.copy(pipeline)
            pipeline.max_corrective_searches = 0
        result = pipeline.run(question, top_k=top_k)
        used, rejected = result.used_chunks, result.rejected_chunks
        found_first = [*used, *rejected]
        if len(result.searches) > 1:  # a later search only adds to the end of both lists
            first = result.searches[0]
            found_first = [*used[: first.kept], *rejected[: first.found - first.kept]]
        return Answered(
            result.answer,
            used,
            found_first,
            [*used, *rejected],
            searches=len(result.searches),
            attempts=result.attempts,
            status=result.evaluation_status,
        )
    if config == "agent":
        assert container.agent is not None
        run = container.agent.run(question)
        if run.status != "completed" or run.answer is None:  # an outage is not a wrong answer
            raise LLMError(f"agent run {run.status}: {run.error}")
        evidence = [RetrievedChunk(chunk=chunk, score=1.0) for chunk in collect_evidence(run.steps)]
        return Answered(
            run.answer,
            evidence,
            evidence,
            evidence,
            searches=sum(step.call.tool == "document_search" for step in run.steps),
            attempts=run.attempts,
        )
    raise ValueError(f"unknown configuration {config!r}")


def answer_setup(container: Container, top_k: int) -> dict[str, Any]:
    """What decides the answers of all configurations: for a checkpoint's first line."""
    from . import pipeline as pipeline_module
    from .agents import _prompting, evaluator, generator, guardrail
    from .orchestration import tools, workflow

    settings = container.settings
    return {
        "generator": settings.generator_model,
        "guardrail": settings.guardrail_model,
        "evaluator": settings.evaluator_model,
        "top_k": top_k,
        "eval_threshold": settings.eval_threshold,
        "guardrail_threshold": settings.guardrail_threshold,
        "corrective_searches": settings.max_corrective_searches,
        "reranker": settings.rerank_model,
        "corpus": container.corpus_fingerprint(),
        "code": code_fingerprint(
            pipeline_module, _prompting, evaluator, generator, guardrail, tools, workflow
        ),
    }


@dataclass
class ComparisonReport:
    questions: int
    configs: list[str]
    judge_model: str
    threshold: float
    top_k: int
    summary: dict[str, dict[str, Any]] = field(default_factory=dict)
    per_question: list[dict[str, Any]] = field(default_factory=list)
    judge_tokens: int = 0
    # Why the run ended early, if it did: the summary then covers only what is finished.
    stopped: str | None = None


def compare_answers(
    container: Container,
    items: list[GoldenItem],
    configs: tuple[str, ...] = CONFIGS,
    *,
    top_k: int = 3,
    tokens_per_minute: int = 6000,
    client: PacedClient | None = None,
    checkpoint: Path | None = None,
    on_row: Callable[[dict[str, Any]], None] | None = None,
) -> ComparisonReport:
    """Answer every question with every configuration and grade the answers (spends LLM quota).

    Results are kept in ``checkpoint``, and a rerun with the same file continues there.
    """
    pipeline = container.pipeline
    if pipeline is None:
        raise ScragError("answer comparison needs an LLM key")
    paced = client or PacedClient(
        pipeline.generator.client, Limits(tokens_per_minute=tokens_per_minute)
    )
    finished = None
    if checkpoint is not None:
        finished = Checkpoint(checkpoint, answer_setup(container, top_k), ("id", "config"))
    with asking_through(paced, pipeline, container.agent):
        progress = work_through(
            (
                (
                    {"id": item.id, "kind": item.kind, "config": config},
                    partial(_measure, container, paced, config, item, top_k),
                )
                for item in items
                for config in configs
            ),
            finished,
            on_row,
        )
    return ComparisonReport(
        questions=len(items),
        configs=list(configs),
        judge_model=pipeline.evaluator.model,
        threshold=pipeline.eval_threshold,
        top_k=top_k,
        summary=_summarize(progress.rows, configs, pipeline.eval_threshold),
        per_question=progress.rows,
        judge_tokens=sum(row.get("judge_tokens", 0) for row in progress.rows),
        stopped=progress.stopped,
    )


def _measure(
    container: Container, client: PacedClient, config: str, item: GoldenItem, top_k: int
) -> dict[str, Any]:
    """The result of one question and configuration."""
    assert container.pipeline is not None
    method, grading = UsageLedger(), UsageLedger()
    try:
        start, waited = time.perf_counter(), client.waited_s
        with track_usage(method):
            answered = answer_with(container, config, item.question, top_k)
        latency_ms = (time.perf_counter() - start - (client.waited_s - waited)) * 1000
        with track_usage(grading):
            verdict = container.pipeline.evaluator.evaluate(
                item.question, answered.answer, answered.context
            )
    except EvaluationStopped:
        raise
    except ScragError as exc:
        return {"error": exc.code}
    return {
        "expect_abstain": item.expect_abstain,
        "abstained": declines(answered.answer),
        "score": verdict.score,
        "judge_status": verdict.status,
        "keyword_coverage": keyword_coverage(answered.answer, item),
        "latency_ms": round(latency_ms, 1),
        "tokens": method.total_tokens,
        "llm_calls": method.calls,
        "judge_tokens": grading.total_tokens,
    }


def _summarize(
    rows: list[dict[str, Any]], configs: tuple[str, ...], threshold: float
) -> dict[str, dict[str, Any]]:
    summary: dict[str, dict[str, Any]] = {}
    for config in configs:
        ok = [r for r in rows if r["config"] == config and "error" not in r]
        scored = [r["score"] for r in ok if r["score"] is not None]

        def avg(key: str, subset: list[dict[str, Any]]) -> float | None:
            values = [r[key] for r in subset if r.get(key) is not None]
            return round(mean(values), 4) if values else None

        def rate(subset: list[dict[str, Any]]) -> float | None:
            return round(sum(r["abstained"] for r in subset) / len(subset), 4) if subset else None

        unanswerable = [r for r in ok if r.get("expect_abstain")]
        answerable = [r for r in ok if not r.get("expect_abstain")]

        summary[config] = {
            "answered": len(ok),
            "errors": sum(1 for r in rows if r["config"] == config and "error" in r),
            "mean_judge_score": round(mean(scored), 4) if scored else None,
            "pass_rate": round(sum(s >= threshold for s in scored) / len(scored), 4)
            if scored
            else None,
            "keyword_coverage": avg("keyword_coverage", answerable),
            "keyword_coverage_by_kind": {
                kind: avg("keyword_coverage", [r for r in answerable if r["kind"] == kind])
                for kind in sorted({r["kind"] for r in answerable})
            },
            # Unanswerable questions: share answered with "not in the context".
            "abstain_rate": rate(unanswerable),
            # Answerable questions wrongly declined.
            "false_abstain_rate": rate(answerable),
            "mean_latency_ms": avg("latency_ms", ok),
            "mean_tokens": avg("tokens", ok),
            "mean_llm_calls": avg("llm_calls", ok),
        }
    return summary
