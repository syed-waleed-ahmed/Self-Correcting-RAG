"""Pacing, daily limits, checkpoints and the reply store of evaluation runs (no network)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from scrag.errors import LLMEmptyReplyError, LLMError, LLMRateLimitError
from scrag.evaluation import GoldenItem, evaluate_answers
from scrag.evaluation_compare import compare_answers
from scrag.evaluation_runs import (
    NO_LIMITS,
    Checkpoint,
    EvaluationStopped,
    Limits,
    PacedClient,
    ReplyStore,
    SetupChangedError,
    UsageLog,
    work_through,
)
from scrag.usage import UsageLedger, track_usage

from .conftest import FakeChatClient, make_container, verdict
from .test_observability import MeteredChat

ASK = {"model": "m", "system": "You are an evaluator", "user": "u"}


class Clock:
    def __init__(self) -> None:
        self.now = 1_000_000.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def refused(message: str, status: int = 429, retry_after: str | None = None) -> LLMError:
    """A provider error as the real client raises it."""
    headers = {} if retry_after is None else {"retry-after": retry_after}
    cause = Exception(message)
    cause.status_code = status  # type: ignore[attr-defined]
    cause.response = SimpleNamespace(headers=headers)  # type: ignore[attr-defined]
    error = (LLMRateLimitError if status == 429 else LLMError)(f"LLM: {message}")
    error.__cause__ = cause
    return error


def paced(chat, limits=NO_LIMITS, clock=None, **options) -> PacedClient:
    clock = clock or Clock()
    usage = options.pop("usage", None) or UsageLog(clock=clock)
    return PacedClient(chat, limits, usage=usage, sleep=clock.sleep, **options)


# --- limits per minute ---------------------------------------------------------------------
def test_requests_per_minute_are_waited_for():
    clock = Clock()
    client = paced(FakeChatClient(), Limits(2, None, {}), clock)
    client.complete(**ASK)
    clock.now += 10
    client.complete(**ASK)
    assert clock.slept == []
    client.complete(**ASK)  # the first one has to leave the minute
    assert clock.slept == [50.0] and client.waited_s == 50.0


def test_tokens_per_minute_are_waited_for():
    clock = Clock()
    client = paced(MeteredChat(), Limits(None, 600, {}), clock)
    client.usage.add("m", 1, 500, 5)
    client.usage.add("another", 1, 10_000, 5)  # limits are per model
    client.complete(**ASK, max_tokens=50)
    assert clock.slept == []
    client.complete(**ASK, max_tokens=200)
    assert clock.slept == [60.0]


def test_a_request_counts_with_its_max_tokens_towards_the_output_limit():
    clock = Clock()
    client = paced(MeteredChat(), Limits(None, None, {"m": 1000}), clock)
    client.usage.add("m", 1, 900, 300)
    client.complete(**ASK, max_tokens=700)
    assert clock.slept == []
    client.complete(**ASK, max_tokens=800)  # 300 + 5 + 800 don't fit
    assert clock.slept == [60.0]


def test_a_rate_limit_is_waited_out_as_long_as_the_provider_says():
    clock = Clock()
    chat = FakeChatClient(evaluator=[refused("per minute (TPM)", retry_after="7"), "fine"])
    client = paced(chat, clock=clock)
    assert client.complete(**ASK) == "fine"
    assert clock.slept == [7.0]
    assert client.usage.requests_today("m") == 2  # the refused one counts, too


# --- stopping ------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "error",
    [
        refused("Rate limit reached on requests per day (RPD): Limit 100, Used 100"),
        refused("Rate limit reached", retry_after="860"),
        refused("Request too large on output tokens per minute"),
        refused("invalid api key", status=401),
    ],
)
def test_what_waiting_does_not_solve_stops_the_evaluation(error):
    clock = Clock()
    with pytest.raises(EvaluationStopped):
        paced(FakeChatClient(evaluator=error), clock=clock).complete(**ASK)
    assert clock.slept == []


def test_an_outage_stops_the_evaluation_after_a_few_tries():
    clock = Clock()
    chat = FakeChatClient(evaluator=refused("bad gateway", status=502))
    with pytest.raises(EvaluationStopped, match="does not answer"):
        paced(chat, clock=clock).complete(**ASK)
    assert len(chat.calls) == 5 and len(clock.slept) == 4


def test_a_model_that_fails_by_itself_is_a_result():
    chat = FakeChatClient(evaluator=LLMEmptyReplyError("nothing"))
    with pytest.raises(LLMEmptyReplyError):
        paced(chat).complete(**ASK)
    assert len(chat.calls) == 1


def test_the_daily_share_holds_across_restarts_and_ends_after_a_day(tmp_path):
    clock = Clock()

    def client(chat):
        limits = Limits(None, None, {}, {"m": 2})
        return paced(chat, limits, clock, usage=UsageLog(tmp_path, clock=clock))

    chat = FakeChatClient()
    client(chat).complete(**ASK)
    client(chat).complete(**ASK)
    with pytest.raises(EvaluationStopped, match="2 requests"):
        client(chat).complete(**ASK)
    client(chat).complete(**{**ASK, "model": "org/other"})
    assert len(chat.calls) == 3
    clock.now += 24 * 3600
    client(chat).complete(**ASK)
    assert len(chat.calls) == 4


def test_agents_do_not_go_on_without_a_model_whose_quota_is_used_up(settings, sample_chunks):
    """They would for any LLMError: an unchecked answer would count as a result."""
    container = make_container(settings, sample_chunks)
    assert container.pipeline is not None
    answered = FakeChatClient(evaluator=refused("requests per day (RPD)"))
    items = [GoldenItem(f"q{n}", "what is rag", ("doc0.txt",)) for n in range(3)]
    report = evaluate_answers(container.pipeline, items, client=paced(answered))
    assert (report.questions, report.planned, report.errors) == (0, 3, 0)
    assert report.stopped is not None and "daily limit" in report.stopped


# --- replies -------------------------------------------------------------------------------
def test_the_same_request_is_asked_once_and_costs_the_same(tmp_path):
    chat = MeteredChat(evaluator=["first", "second"])
    client = paced(chat, replies=ReplyStore(tmp_path / "r.jsonl"))
    assert client.complete(**ASK, temperature=0.2) == "first"
    again = paced(chat, replies=ReplyStore(tmp_path / "r.jsonl"))  # another process
    ledger = UsageLedger()
    with track_usage(ledger):
        reply = again.complete(**ASK, temperature=0.2)
    assert reply == "first" and reply.model == "m" and len(chat.calls) == 1
    assert (ledger.calls, ledger.total_tokens) == (1, 15)  # what it would have cost
    assert again.complete(**ASK, temperature=0.0) == "second"


# --- checkpoints ---------------------------------------------------------------------------
def test_a_rerun_continues_behind_the_finished_results(tmp_path):
    path = tmp_path / "runs" / "c.jsonl"
    asked = []

    def run(stop_at=None):
        def measure(n):
            if n == stop_at:
                raise EvaluationStopped("quota")
            asked.append(n)
            return {"value": n * 10} if n != 1 else {"error": "llm_error"}

        work = [({"id": n}, lambda n=n: measure(n)) for n in range(4)]
        return work_through(work, Checkpoint(path, {"model": "m"}, ("id",)))

    first = run(stop_at=2)
    assert (first.planned, first.stopped) == (4, "quota")
    assert first.rows == [{"id": 0, "value": 0}, {"id": 1, "error": "llm_error"}]
    second = run()
    assert asked == [0, 1, 1, 2, 3]  # the failed one again, the finished one not
    assert second.stopped is None and [row["id"] for row in second.rows] == [0, 1, 2, 3]
    assert [row["id"] for row in run(stop_at=1).rows] == [0, 2, 3]  # known ones are kept


def test_a_line_that_a_crash_cut_off_is_measured_again(tmp_path):
    path = tmp_path / "c.jsonl"
    Checkpoint(path, {}, ("id",)).add({"id": "a", "v": 1})
    with path.open("a", encoding="utf-8") as file:
        file.write('{"id": "b", "v"')
    checkpoint = Checkpoint(path, {}, ("id",))
    assert checkpoint.get({"id": "a"}) and checkpoint.get({"id": "b"}) is None
    checkpoint.add({"id": "b", "v": 2})
    assert [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()][1:] == [
        {"id": "a", "v": 1},
        {"id": "b", "v": 2},
    ]


def test_results_of_another_setup_do_not_mix(tmp_path):
    path = tmp_path / "c.jsonl"
    Checkpoint(path, {"model": "a", "top_k": 5}, ("id",))
    with pytest.raises(SetupChangedError, match=r"\(model\)"):
        Checkpoint(path, {"model": "b", "top_k": 5}, ("id",))


def test_a_comparison_continues_at_the_configuration_where_it_stopped(
    settings, sample_chunks, tmp_path
):
    item = GoldenItem("q", "what is rag", ("doc0.txt",), ("retrieval",))
    path = tmp_path / "c.jsonl"

    def run(chat):
        container = make_container(settings, sample_chunks, chat)
        return compare_answers(
            container, [item], ("hybrid", "no_search"), client=paced(chat), checkpoint=path
        )

    stopped = run(
        MeteredChat(generator=["Retrieval.", refused("tokens per day (TPD)")], evaluator=verdict(1))
    )
    assert [row["config"] for row in stopped.per_question] == ["hybrid"]
    assert stopped.stopped and stopped.summary["no_search"]["answered"] == 0
    chat = MeteredChat(generator="Retrieval.", evaluator=verdict(1))
    finished = run(chat)
    assert finished.stopped is None and finished.judge_tokens == 2 * 15
    assert [row["config"] for row in finished.per_question] == ["hybrid", "no_search"]
    assert chat.calls.count("generator") == 1  # only for the missing configuration
