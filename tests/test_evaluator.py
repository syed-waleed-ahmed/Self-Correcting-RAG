"""The evaluator: what it makes of a reply, and what counts as support."""

from __future__ import annotations

import json

import pytest

from scrag.agents.evaluator import MAX_EXPLANATION_CHARS, Evaluation, EvaluatorAgent
from scrag.llm.client import Completion
from scrag.models import Chunk, RetrievedChunk

from .conftest import FakeChatClient

CHUNKS = [
    RetrievedChunk(chunk=Chunk(id=str(i), source=f"{i}.md", text=f"text {i}"), score=1.0)
    for i in (1, 2)
]


def _claim(text: str, documents: object = (1,), supported: object = True) -> dict:
    documents = list(documents) if isinstance(documents, tuple) else documents
    return {"claim": text, "documents": documents, "supported": supported}


def _evaluate(claims: object, answer: str = "An answer.", **reply: object) -> Evaluation:
    body = {"claims": claims, "missing": "", "question_answered": True, **reply}
    client = FakeChatClient(evaluator=json.dumps(body))
    return EvaluatorAgent(client, model="m").evaluate("q", answer, CHUNKS)


def test_the_score_is_the_share_of_supported_claims():
    result = _evaluate(
        [_claim("the fee is 500 EUR"), _claim("the landlord pays", (2,), False), _claim("c", (2,))]
    )
    assert result.score == pytest.approx(2 / 3) and result.ok
    assert result.explanation == (
        "2 of 3 claims are supported by the documents. Not supported: the landlord pays."
    )
    assert [claim.documents for claim in result.claims] == [[1], [2], [2]]


def test_support_needs_a_document_that_exists():
    result = _evaluate([_claim("a", ()), _claim("b", (3,)), _claim("c", "1"), _claim("d", (0, 2))])
    assert [claim.supported for claim in result.claims] == [False, False, False, True]
    assert result.claims[3].documents == [2]


def test_what_is_missing_is_reported_with_the_claims():
    result = _evaluate([_claim("a")], missing="  who \n pays ")
    assert result.missing == "who pays" and result.score == 1.0
    assert result.explanation == (
        "The answer's one claim is supported by the documents. Missing: who pays."
    )


def test_an_answer_that_declines_has_no_score():
    for claims in ([], [_claim("the documents do not say", (), False)]):
        result = _evaluate(claims, "The documents do not say who pays.", question_answered=False)
        assert result.abstained and result.score is None and result.ok
        assert not result.passes(0.0)


@pytest.mark.parametrize(
    "answer",
    ["The documents do not state the fee. The rooms are heated [1].", "The rooms are heated [1]."],
)
def test_a_true_answer_to_something_else_is_not_a_pass(answer):
    # The judge lists the side fact as a supported claim: the share alone would be 1.0.
    result = _evaluate(
        [_claim("the rooms are heated")], answer, missing="the fee", question_answered=False
    )
    assert result.abstained and result.score is None and not result.passes(0.0)
    assert [claim.text for claim in result.claims] == ["the rooms are heated"]
    assert result.explanation.endswith("Missing: the fee.")


def test_what_a_declining_answer_invents_is_still_reported():
    result = _evaluate(
        [
            _claim("the documents do not state the fee", (), False),
            _claim("500 is usual", (), False),
        ],
        "The documents do not state the fee, but 500 is usual.",
        question_answered=False,
    )
    assert result.abstained and [c.supported for c in result.claims] == [False]
    assert "Not supported: 500 is usual." in result.explanation


def test_saying_what_the_documents_leave_out_does_not_lower_the_score():
    result = _evaluate(
        [_claim("the fee is 500 EUR"), _claim("The context does not say who pays", (), False)],
        "The fee is 500 EUR [1]. The context does not say who pays.",
    )
    assert result.score == 1.0 and len(result.claims) == 1
    # A document's own "does not cover" is a fact like any other.
    result = _evaluate([_claim("the insurance does not cover pets", (), False)])
    assert result.score == 0.0


def test_an_invented_answer_to_something_else_is_not_declining():
    result = _evaluate(
        [_claim("Paris is in France", (), False)], "Paris is in France.", question_answered=False
    )
    assert not result.abstained and result.score == 0.0


@pytest.mark.parametrize(
    "reply",
    [
        "totally not json",
        '{"score": 0.9, "explanation": "supported"}',
        '{"claims": "none", "missing": "", "question_answered": true}',
        '{"claims": [{"claim": "a", "documents": [1]}], "missing": "", "question_answered": true}',
        '{"claims": ["a"], "missing": "", "question_answered": true}',
        '{"claims": [], "missing": "", "question_answered": true}',  # it answers, with no claim?
        '{"claims": [], "missing": ""}',
        # The answer says nothing about the documents, so this claim can't be its only one.
        (
            '{"claims": [{"claim": "the context does not say", "documents": [], '
            '"supported": false}], "missing": "", "question_answered": true}'
        ),
    ],
)
def test_an_unusable_reply_is_not_a_grade(reply):
    result = EvaluatorAgent(FakeChatClient(evaluator=reply), model="m").evaluate("q", "a", CHUNKS)
    assert result.status == "invalid" and result.score is None and not result.ok


def test_explanations_are_bounded():
    result = _evaluate([_claim("x" * 400, (), False) for _ in range(20)])
    assert len(result.explanation) == MAX_EXPLANATION_CHARS


def test_the_verdict_names_the_model_that_gave_it():
    body = json.dumps({"claims": [_claim("a")], "missing": "", "question_answered": True})

    class Client(FakeChatClient):
        def complete(self, **kwargs):
            return Completion.of(body, model="a-fallback")

    assert EvaluatorAgent(Client(), model="m").evaluate("q", "a", CHUNKS).model == "a-fallback"
