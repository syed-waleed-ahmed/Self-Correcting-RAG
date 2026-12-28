"""Evaluation runs that spend a free-tier quota and rarely fit into one day.

* :class:`PacedClient` keeps every model under its limits per minute. When a daily limit
  is reached, or the provider is down, it raises :class:`EvaluationStopped`.
* :class:`Checkpoint` keeps each finished result, so that a rerun continues behind it.
* :func:`work_through` puts the two together: the results so far, and why it stopped.

``EvaluationStopped`` is not an ``LLMError`` on purpose. The agents go on without a model
that fails, which is right for a visitor and wrong here: an answer that nobody checked,
because the quota was used up, would count as a result of the pipeline.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import ModuleType
from typing import Any

from .errors import LLMError, LLMModelUnavailableError, LLMRateLimitError, ScragError
from .llm.client import ChatClient, Completion
from .logging_config import get_logger
from .observability import metrics
from .orchestration.workflow import AgentWorkflow
from .pipeline import SelfCorrectingRAGPipeline
from .usage import UsageLedger, current_ledger, track_usage

logger = get_logger(__name__)

Row = dict[str, Any]

_DAY_S = 24 * 3600.0
_MINUTE_S = 60.0
_DAILY = re.compile(r"per day|\b[RT]PD\b", re.IGNORECASE)
_LONGEST_WAIT_S = 300.0  # a provider that asks for more means a daily limit
_MAX_FAILURES = 4  # in a row, for one call
_TYPICAL_OUTPUT_TOKENS = 500


class EvaluationStopped(ScragError):
    """The evaluation can't go on now; what is finished stays, and a rerun continues."""

    code = "evaluation_stopped"


class SetupChangedError(ScragError, ValueError):
    """A checkpoint file was made with another setup than the evaluation has now."""

    code = "evaluation_setup_changed"


# --- what was spent ------------------------------------------------------------------------
@dataclass(frozen=True)
class Spent:
    at: float  # seconds since the epoch: a rerun is another process
    requests: int
    tokens: int
    output_tokens: int


class UsageLog:
    """What each model was asked for. In a directory, with a file per model, it also counts
    what earlier runs and other scripts have spent."""

    def __init__(
        self, directory: Path | None = None, *, clock: Callable[[], float] = time.time
    ) -> None:
        self.clock = clock
        self._directory = directory
        self._spent: dict[str, list[Spent]] = {}

    def _of(self, model: str) -> list[Spent]:
        if model not in self._spent:
            path = self._path(model)
            self._spent[model] = [Spent(**raw) for raw in _read_lines(path)] if path else []
        return self._spent[model]

    def _path(self, model: str) -> Path | None:
        return self._directory / f"usage-{slug(model)}.jsonl" if self._directory else None

    def add(self, model: str, requests: int, tokens: int, output_tokens: int) -> None:
        spent = Spent(self.clock(), requests, tokens, output_tokens)
        self._of(model).append(spent)
        if path := self._path(model):
            _append_line(path, spent.__dict__)

    def within(self, model: str, seconds: float) -> list[Spent]:
        """The entries of the last ``seconds``, oldest first."""
        start = self.clock() - seconds
        return [spent for spent in self._of(model) if spent.at > start]

    def requests_today(self, model: str) -> int:
        """In the last 24 hours: the provider's day has no fixed start."""
        return sum(spent.requests for spent in self.within(model, _DAY_S))


# --- replies -------------------------------------------------------------------------------
class ReplyStore:
    """Replies by request. The same request is asked only once, also after a restart.

    That saves quota, and it makes configurations comparable: where two of them ask the
    same, they get the same reply, so they differ by what they do and not by chance.
    The file holds model output about the evaluated documents. Keep it out of the
    repository if their licence is not the repository's.
    """

    def __init__(self, path: Path | None = None) -> None:
        self._path = path
        self._replies: dict[str, Row] = {}
        for raw in _read_lines(path) if path else []:
            self._replies[raw["key"]] = raw

    def get(self, key: str) -> Row | None:
        return self._replies.get(key)

    def add(self, reply: Row) -> None:
        self._replies[reply["key"]] = reply
        if self._path:
            _append_line(self._path, reply)


# --- the client ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Limits:
    """Per model. The defaults stay a little under Groq's free tier; None: no limit."""

    requests_per_minute: int | None = 9
    tokens_per_minute: int | None = 7000
    # Groq holds a request against this limit with its whole max_tokens.
    output_tokens_per_minute: Mapping[str, int] = field(
        default_factory=lambda: {"qwen/qwen3.8-27b": 1000}
    )
    # In 24 hours; the public demo needs a part of the free quota, too.
    daily_requests: Mapping[str, int] = field(default_factory=dict)


NO_LIMITS = Limits(None, None, {}, {})


class PacedClient:
    """A :class:`ChatClient` for evaluations: waits for the limits per minute instead of
    failing, one request at a time, and stops the evaluation at a daily limit."""

    def __init__(
        self,
        inner: ChatClient,
        limits: Limits | None = None,
        *,
        usage: UsageLog | None = None,
        replies: ReplyStore | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.inner = inner
        self.limits = limits or Limits()
        self.usage = usage or UsageLog()
        self.replies = replies
        self.waited_s = 0.0  # in all, to be taken off a measured duration
        self._sleep = sleep
        self._lock = threading.Lock()

    def complete(self, *, model: str, system: str, user: str, **options: Any) -> str:
        request = {"model": model, "system": system, "user": user, **options}
        key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
        with self._lock:
            known = self.replies.get(key) if self.replies else None
            if known is None:
                known = self._ask(request, key)
                if self.replies:
                    self.replies.add(known)
            elif (ledger := current_ledger()) is not None:
                ledger.record(known["model"], known["prompt_tokens"], known["completion_tokens"])
        return Completion.of(known["text"], model=known["model"], truncated=known["truncated"])

    def _ask(self, request: dict[str, Any], key: str) -> Row:
        model = request["model"]
        failures = 0
        while True:
            self._wait_for_room(request)
            own = UsageLedger()
            sent = _requests_sent(model)
            try:
                with track_usage(own):
                    reply = self.inner.complete(**request)
            except LLMError as exc:
                self._record(model, _requests_sent(model) - sent, own)
                failures += 1
                delay = _delay(exc, model, failures)
                if delay is None:
                    raise
                logger.warning("%s: %s; next try in %.0f s", model, exc.code, delay)
                self._wait(delay)
                continue
            self._record(model, _requests_sent(model) - sent, own)
            return {
                "key": key,
                "model": getattr(reply, "model", None) or model,
                "text": str(reply),
                "truncated": getattr(reply, "truncated", False),
                "prompt_tokens": own.prompt_tokens,
                "completion_tokens": own.completion_tokens,
            }

    def _record(self, model: str, requests: int, own: UsageLedger) -> None:
        # Other clients than the real one don't count their requests.
        self.usage.add(model, max(1, requests), own.total_tokens, own.completion_tokens)

    def _wait_for_room(self, request: dict[str, Any]) -> None:
        model, limits = request["model"], self.limits
        share = limits.daily_requests.get(model)
        if share is not None and self.usage.requests_today(model) >= share:
            raise EvaluationStopped(f"{model}: its {share} requests for 24 hours are used up")
        output = request.get("max_tokens") or _TYPICAL_OUTPUT_TOKENS
        prompt = len(json.dumps(request)) // 4
        most_output = limits.output_tokens_per_minute.get(model)
        while recent := self.usage.within(model, _MINUTE_S):
            tokens = sum(s.tokens for s in recent) + prompt + min(output, _TYPICAL_OUTPUT_TOKENS)
            if (
                _fits(sum(s.requests for s in recent) + 1, limits.requests_per_minute)
                and _fits(tokens, limits.tokens_per_minute)
                and _fits(sum(s.output_tokens for s in recent) + output, most_output)
            ):
                return
            self._wait(recent[0].at + _MINUTE_S - self.usage.clock())

    def _wait(self, seconds: float) -> None:
        seconds = max(0.5, seconds)
        self.waited_s += seconds
        self._sleep(seconds)


def _fits(value: int, limit: int | None) -> bool:
    return limit is None or value <= limit


def _requests_sent(model: str) -> int:
    """By this process so far, retries and refused requests included."""
    return sum(
        int(metrics.sample("scrag_llm_calls_total", {"model": model, "outcome": outcome}))
        for outcome in ("ok", "empty", "error", "rate_limited")
    )


def _delay(exc: LLMError, model: str, failures: int) -> float | None:
    """Seconds until the next try, or None if the failure is the model's own (an empty or
    unusable reply). Raises when trying again now would not help."""
    cause = exc.__cause__
    status = getattr(cause, "status_code", None)
    if isinstance(exc, LLMRateLimitError):
        after = _retry_after(cause)
        if _DAILY.search(str(exc)) or after > _LONGEST_WAIT_S:
            raise EvaluationStopped(f"{model}: the provider's daily limit is reached") from exc
        if "too large" in str(exc).lower():
            raise EvaluationStopped(f"{model}: one request is larger than its limit") from exc
        if failures > _MAX_FAILURES:
            raise EvaluationStopped(f"{model}: still rate limited after waiting") from exc
        return after or _MINUTE_S
    if isinstance(exc, LLMModelUnavailableError) or status in (401, 403):
        raise EvaluationStopped(f"{model}: the provider refuses it (status {status})") from exc
    if _is_outage(cause, status):
        if failures > _MAX_FAILURES:
            raise EvaluationStopped(f"{model}: the provider does not answer") from exc
        return 5.0 * 2**failures
    return None


def _is_outage(cause: BaseException | None, status: int | None) -> bool:
    if status is not None:
        return status >= 500 or status in (408, 409)
    from openai import APIConnectionError  # timeouts included

    return isinstance(cause, APIConnectionError)


def _retry_after(cause: BaseException | None) -> float:
    headers = getattr(getattr(cause, "response", None), "headers", None) or {}
    try:
        return max(0.0, float(headers.get("retry-after", "")))
    except ValueError:
        return 0.0


@contextmanager
def asking_through(
    client: ChatClient, pipeline: SelfCorrectingRAGPipeline, agent: AgentWorkflow | None = None
) -> Iterator[None]:
    """Let the pipeline and the agent use ``client``, without their time limits: with
    pacing, a run can take minutes."""
    members: list[Any] = [pipeline.guardrail, pipeline.generator, pipeline.evaluator]
    if agent is not None:
        members.append(agent)
    clients = [member.client for member in members]
    timeout, limits = pipeline.timeout_s, None if agent is None else agent.limits
    try:
        for member in members:
            member.client = client
        pipeline.timeout_s = None
        if agent is not None:
            agent.limits = replace(agent.limits, timeout_s=_DAY_S)
        yield
    finally:
        for member, own in zip(members, clients, strict=True):
            member.client = own
        pipeline.timeout_s = timeout
        if agent is not None and limits is not None:
            agent.limits = limits


# --- finished results ----------------------------------------------------------------------
class Checkpoint:
    """Finished results in a JSON Lines file, one each, behind a line with the setup.

    ``identity`` names the fields that tell the results apart. A file that was made with
    another setup (models, prompts, limits) is refused: its results don't mix with new ones.
    """

    def __init__(self, path: Path, setup: Mapping[str, Any], identity: Sequence[str]) -> None:
        self.path = path
        self._identity = tuple(identity)
        self._rows: dict[tuple[Any, ...], Row] = {}
        wanted = json.loads(json.dumps(dict(setup)))
        lines = _read_lines(path)
        if not lines:
            _append_line(path, {"setup": wanted})
            return
        found = lines[0].get("setup")
        if found != wanted:
            old = found if isinstance(found, dict) else {}
            changed = [k for k in {**old, **wanted} if old.get(k) != wanted.get(k)]
            raise SetupChangedError(
                f"{path} was made with another setup ({', '.join(changed)}). "
                "Name another checkpoint file, or delete this one."
            )
        for row in lines[1:]:
            self._rows[self._key(row)] = row

    def _key(self, row: Mapping[str, Any]) -> tuple[Any, ...]:
        return tuple(row[name] for name in self._identity)

    def get(self, identity: Mapping[str, Any]) -> Row | None:
        return self._rows.get(self._key(identity))

    def add(self, row: Row) -> None:
        _append_line(self.path, row)
        self._rows[self._key(row)] = row


@dataclass
class Progress:
    planned: int
    rows: list[Row] = field(default_factory=list)
    stopped: str | None = None  # why, if not everything planned was done


def work_through(
    work: Iterable[tuple[Row, Callable[[], Row]]],
    checkpoint: Checkpoint | None = None,
    on_row: Callable[[Row], None] | None = None,
) -> Progress:
    """Measure everything in ``work`` that the checkpoint doesn't have yet.

    ``work`` holds pairs: what identifies a result, and the function that measures the
    rest of it. A result with an ``error`` is reported but not kept, so a rerun tries again.
    """
    progress = Progress(planned=0)
    for identity, measure in work:
        progress.planned += 1
        row = checkpoint.get(identity) if checkpoint else None
        if row is None:
            if progress.stopped:
                continue  # but later results may be in the checkpoint
            try:
                row = {**identity, **measure()}
            except EvaluationStopped as exc:
                progress.stopped = str(exc)
                continue
            if checkpoint and "error" not in row:
                checkpoint.add(row)
            if on_row is not None:
                on_row(row)
        progress.rows.append(row)
    return progress


def code_fingerprint(*modules: ModuleType) -> str:
    """Changes with the source of ``modules``: prompts, limits and how replies are read."""
    digest = hashlib.sha256()
    for module in modules:
        assert module.__file__ is not None
        digest.update(Path(module.__file__).read_text(encoding="utf-8").encode())
    return digest.hexdigest()[:16]


def slug(name: str) -> str:
    """``name`` as a part of a file name: "openai/gpt-oss-20b" becomes "openai-gpt-oss-20b"."""
    return re.sub(r"[^\w.]+", "-", name).strip("-")


# --- files ---------------------------------------------------------------------------------
def _read_lines(path: Path) -> list[Row]:
    """The file's objects. A last line without its end was cut off by a crash: it is
    removed, so that the next one starts on a line of its own."""
    if not path.exists():
        return []
    data = path.read_bytes()
    whole = data.rfind(b"\n") + 1
    if whole < len(data):
        with path.open("r+b") as file:
            file.truncate(whole)
    return [json.loads(line) for line in data[:whole].split(b"\n") if line.strip()]


def _append_line(path: Path, row: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(row) + "\n")
