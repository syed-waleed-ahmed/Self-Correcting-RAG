"""Searching again: when the first results, or the answer, turn out to lack something."""

from __future__ import annotations

import json

import pytest

from scrag.errors import DatabaseUnavailableError, LLMError
from scrag.models import Chunk, RetrievedChunk
from scrag.pipeline import NOT_COVERED_ANSWER

from .conftest import ABSTAINS, FakeChatClient, make_container, ratings, verdict

QUESTION = "what is the fee"


class ScriptedRetriever:
    """Returns the chunks listed for a query, and remembers what was asked."""

    mode = "hybrid"

    def __init__(self, results: dict[str, list[str]]) -> None:
        self.results = results
        self.queries: list[str] = []

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        self.queries.append(query)
        return [
            RetrievedChunk(chunk=Chunk(id=text, source=f"{text}.md", text=text), score=1 - i / 10)
            for i, text in enumerate(self.results.get(query, []))
        ]


def _run(settings, chat: FakeChatClient, results: dict[str, list[str]], **overrides):
    retriever = ScriptedRetriever(results)
    settings.guardrail_mode = "batch"
    pipeline = make_container(settings, [], chat, **overrides).pipeline
    events: list[dict] = []
    result = pipeline.run(QUESTION, retriever=retriever, on_event=events.append)
    return result, retriever, events


def _texts(chunks: list[RetrievedChunk]) -> list[str]:
    return [rc.chunk.text for rc in chunks]


def test_an_ordinary_question_takes_one_search_and_three_calls(settings):
    chat = FakeChatClient(guardrail=ratings(0.9, 0.1))
    result, retriever, _ = _run(settings, chat, {QUESTION: ["fee", "garden"]})
    assert retriever.queries == [QUESTION]
    assert chat.calls == ["guardrail", "generator", "evaluator"]
    assert _texts(result.used_chunks) == ["fee"] and _texts(result.rejected_chunks) == ["garden"]
    assert [s.model_dump() for s in result.searches] == [
        {"query": QUESTION, "reason": "question", "found": 2, "kept": 1}
    ]


def test_insufficient_results_are_completed_with_other_words(settings):
    chat = FakeChatClient(
        guardrail=[ratings(0.7, search="monthly charge", sufficient=False), ratings(0.9)]
    )
    result, retriever, events = _run(
        settings, chat, {QUESTION: ["rules"], "monthly charge": ["rules", "charge"]}
    )
    assert retriever.queries == [QUESTION, "monthly charge"]
    assert _texts(result.used_chunks) == ["rules", "charge"]
    assert [(s.reason, s.found, s.kept) for s in result.searches] == [
        ("question", 1, 1),
        ("insufficient", 1, 1),
    ]
    # Only the new chunk is graded, and against the question, not against the other words.
    second = chat.prompts_for("guardrail")[1]
    assert "charge" in second and "rules" not in second and QUESTION in second
    assert [(e["search"], e["reason"]) for e in events if e["stage"] == "retrieve"] == [
        (1, "question"),
        (2, "insufficient"),
    ]
    assert result.evaluation_status == "passed"


def test_rejected_chunks_are_not_used_as_an_answers_context(settings):
    # They used to come back in through the "raw retrieval" fallback.
    chat = FakeChatClient(guardrail=ratings(0.0, 0.1, search="", sufficient=False))
    result, _, _ = _run(settings, chat, {QUESTION: ["garden", "weather"]})
    assert result.answer == NOT_COVERED_ANSWER and result.evaluation_status == "abstained"
    assert result.used_chunks == [] and _texts(result.rejected_chunks) == ["garden", "weather"]
    assert "generator" not in chat.calls


def test_an_unavailable_guardrail_rejects_nothing(settings):
    chat = FakeChatClient(guardrail=LLMError("down"))
    result, retriever, events = _run(settings, chat, {QUESTION: ["fee"]})
    assert _texts(result.used_chunks) == ["fee"] and result.guardrail_failed
    assert retriever.queries == [QUESTION]  # it said nothing about what is missing
    assert result.evaluation_status == "passed"
    assert [e["status"] for e in events if e["stage"] == "guardrail"] == ["error"]


@pytest.mark.parametrize("search", ["", QUESTION, "What  is the FEE"])
def test_a_search_is_not_repeated(settings, search):
    chat = FakeChatClient(guardrail=ratings(0.7, search=search, sufficient=False))
    _, retriever, _ = _run(settings, chat, {QUESTION: ["rules"]})
    assert retriever.queries == [QUESTION]


def test_what_the_answer_lacks_is_searched_before_it_is_rewritten(settings):
    chat = FakeChatClient(
        guardrail=[ratings(0.9), ratings(0.9)],
        generator=["The fee is 500 EUR [1].", "The fee is 500 EUR [1], paid by the tenant [2]."],
        evaluator=[verdict(1.0, missing="who pays the fee"), verdict(1.0)],
    )
    result, retriever, _ = _run(settings, chat, {QUESTION: ["fee"], "who pays the fee": ["tenant"]})
    assert retriever.queries == [QUESTION, "who pays the fee"]
    assert result.searches[1].reason == "incomplete"
    # The first chunk is still document 1, so the first draft's [1] still means the same.
    assert _texts(result.used_chunks) == ["fee", "tenant"]
    # The new chunk was graded against what was missing, not against the whole question.
    assert QUESTION not in chat.prompts_for("guardrail")[1]
    retry = chat.prompts_for("generator")[1]
    assert '<document id="2" source="tenant.md">' in retry and "Missing: who pays the fee" in retry
    assert [a.citations for a in result.attempt_history] == [[1], [1, 2]]
    # Both drafts are fully supported; the second one also answers the whole question.
    assert result.best_attempt == 2 and "tenant" in result.answer


def test_of_equally_good_answers_the_one_with_more_evidence_is_returned(settings):
    def best(found: list[str], *missing: str) -> int:
        chat = FakeChatClient(
            guardrail=ratings(0.9),
            generator=["first", "second"],
            evaluator=[verdict(0.5, missing=text) for text in missing],
        )
        return _run(settings, chat, {QUESTION: ["fee"], "who pays": found})[0].best_attempt

    assert best(["tenant"], "who pays", "when it is due") == 2
    assert best([], "who pays", "who pays") == 1
    assert best(["tenant"], "who pays", "") == 2


@pytest.mark.parametrize("sufficient", [True, False])
def test_a_failed_corrective_search_does_not_lose_the_answer(settings, sufficient):
    class Failing(ScriptedRetriever):
        def retrieve(self, query, top_k=None):
            if self.queries:
                raise DatabaseUnavailableError("down")
            return super().retrieve(query, top_k)

    def chat(score: float) -> FakeChatClient:
        return FakeChatClient(
            guardrail=ratings(score, search="other words", sufficient=sufficient),
            evaluator=verdict(1.0, missing="who pays"),
        )

    settings.guardrail_mode = "batch"
    events: list[dict] = []
    pipeline = make_container(settings, [], chat(0.9)).pipeline
    result = pipeline.run(QUESTION, retriever=Failing({QUESTION: ["fee"]}), on_event=events.append)
    assert result.evaluation_status == "passed" and len(result.searches) == 1
    assert "error" in [e["status"] for e in events if e["stage"] == "retrieve"]

    # Without a single relevant chunk, "not covered" would be a guess.
    pipeline = make_container(settings, [], chat(0.1)).pipeline
    if not sufficient:
        with pytest.raises(DatabaseUnavailableError):
            pipeline.run(QUESTION, retriever=Failing({QUESTION: ["garden"]}))


def test_an_unclear_score_is_not_a_failed_guardrail(settings):
    chat = FakeChatClient(guardrail=ratings(0.1, 0.2, 85))
    result, _, events = _run(settings, chat, {QUESTION: ["a", "b", "c"]})
    assert _texts(result.used_chunks) == ["c"] and not result.guardrail_failed
    assert [e["status"] for e in events if e["stage"] == "guardrail"] == ["done"]


def test_a_correct_answer_is_not_rewritten_when_nothing_more_is_found(settings):
    chat = FakeChatClient(
        guardrail=ratings(0.9), evaluator=verdict(1.0, missing="who pays the fee")
    )
    result, retriever, _ = _run(settings, chat, {QUESTION: ["fee"]})
    assert len(retriever.queries) == 2 and chat.calls.count("generator") == 1
    assert result.evaluation_status == "passed" and result.attempts == 1


def test_a_run_makes_at_most_the_allowed_corrective_searches(settings):
    def chat() -> FakeChatClient:
        return FakeChatClient(
            guardrail=ratings(0.7, search="other words", sufficient=False),
            evaluator=verdict(0.5, missing="something else"),
        )

    results = {QUESTION: ["a"], "other words": ["b"], "something else": ["c"]}
    assert len(_run(settings, chat(), results)[1].queries) == 2
    assert len(_run(settings, chat(), results, max_corrective_searches=0)[1].queries) == 1
    assert len(_run(settings, chat(), results, max_corrective_searches=2)[1].queries) == 3


# --- declining ----------------------------------------------------------------------------


def test_an_answer_that_declines_is_not_a_pass(settings):
    chat = FakeChatClient(
        guardrail=ratings(0.7), generator="The documents do not say.", evaluator=ABSTAINS
    )
    result, _, _ = _run(settings, chat, {QUESTION: ["rules"]})
    assert result.evaluation_status == "abstained" and result.evaluation_score is None
    assert result.attempts == 1  # asking again without new evidence gives the same


def test_declining_is_better_than_an_unsupported_answer_and_worse_than_a_good_one(settings):
    def best(*verdicts: str) -> str:
        chat = FakeChatClient(
            guardrail=ratings(0.9), generator=["first", "second"], evaluator=list(verdicts)
        )
        return _run(settings, chat, {QUESTION: ["a"]})[0].answer

    for settings.eval_threshold in (0.7, 1.0):  # whether 0.8 passes or not
        assert best(verdict(0.4), ABSTAINS) == "second"
        assert best(verdict(0.8), ABSTAINS) == "first"
        assert best(verdict(0.8), verdict(0.9)) == "second"
    result = _run(
        settings, FakeChatClient(guardrail=ratings(0.9), evaluator=verdict(0.8)), {QUESTION: ["a"]}
    )[0]
    assert result.evaluation_status == "below_threshold"  # one claim is without support


# --- guardrail replies ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "reply",
    [
        {"scores": [0.9]},
        {"scores": [0.9], "search_query": 5, "sufficient": "no"},
        {"scores": [0.9], "search_query": None, "sufficient": None},
    ],
)
def test_scores_count_even_if_the_rest_of_the_reply_is_unusable(settings, reply):
    chat = FakeChatClient(guardrail=json.dumps(reply))
    result, retriever, _ = _run(settings, chat, {QUESTION: ["fee"]})
    assert retriever.queries == [QUESTION] and result.used_chunks[0].guardrail_score == 0.9
