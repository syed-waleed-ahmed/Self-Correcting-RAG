from __future__ import annotations

import pytest

from scrag.agents._parsing import parse_json_object
from scrag.agents.evaluator import EvaluatorAgent
from scrag.agents.guardrail import GuardrailAgent
from scrag.errors import LLMError
from scrag.models import Chunk, RetrievedChunk

from .conftest import FakeChatClient


def _rc(text: str, score: float = 0.5) -> RetrievedChunk:
    return RetrievedChunk(chunk=Chunk(id="x", source="s.txt", text=text, position=0), score=score)


# --- parsing helpers -------------------------------------------------------
def test_parse_json_object_tolerates_prose_and_fences():
    assert parse_json_object('{"score": 0.5}') == {"score": 0.5}
    assert parse_json_object('Here you go:\n```json\n{"score": 0.4}\n```') == {"score": 0.4}
    assert parse_json_object("not json at all") is None


# --- guardrail agent -------------------------------------------------------
def test_guardrail_filters_below_threshold():
    client = FakeChatClient(guardrail=["0.9", "0.1"])
    agent = GuardrailAgent(client, model="m", threshold=0.6, max_workers=1)
    kept = agent.filter("q", [_rc("relevant"), _rc("irrelevant")])
    assert [rc.chunk.text for rc in kept] == ["relevant"]
    assert kept[0].guardrail_score == 0.9


def test_guardrail_keeps_chunk_when_llm_fails():
    client = FakeChatClient(guardrail=LLMError("boom"))
    agent = GuardrailAgent(client, model="m", threshold=0.6, max_workers=1)
    kept = agent.filter("q", [_rc("x")])
    assert len(kept) == 1  # failure must not starve the generator of context


# --- guardrail agent, all chunks in one call --------------------------------
def _batch_agent(client) -> GuardrailAgent:
    return GuardrailAgent(client, model="m", threshold=0.6, max_workers=1, mode="batch")


def test_batch_guardrail_uses_one_call():
    client = FakeChatClient(guardrail='{"scores": [0.9, 0.1, "75%"]}')
    kept = _batch_agent(client).filter("q", [_rc("a"), _rc("b"), _rc("c")])
    assert client.calls.count("guardrail") == 1
    assert [rc.chunk.text for rc in kept] == ["a", "c"]
    assert kept[1].guardrail_score == pytest.approx(0.75)


@pytest.mark.parametrize("reply", ["not json", '{"scores": [0.9]}', '{"other": 1}'])
def test_batch_guardrail_falls_back_to_per_chunk(reply):
    client = FakeChatClient(guardrail=[reply, "0.9", "0.2"])
    kept = _batch_agent(client).filter("q", [_rc("a"), _rc("b")])
    assert client.calls.count("guardrail") == 3  # 1 batch + 2 per-chunk
    assert [rc.guardrail_score for rc in kept] == [0.9]


def test_batch_guardrail_provider_failure_keeps_all_without_more_calls():
    client = FakeChatClient(guardrail=LLMError("down"))
    kept = _batch_agent(client).filter("q", [_rc(text) for text in "abcd"])
    assert client.calls.count("guardrail") == 1
    assert len(kept) == 4
    assert all(rc.guardrail_score is None for rc in kept)


def test_guardrail_scores_chunk_by_chunk_unless_told_otherwise():
    assert GuardrailAgent(FakeChatClient(), model="m").mode == "per_chunk"


# --- evaluator agent -------------------------------------------------------
def test_evaluator_parses_score_and_explanation():
    client = FakeChatClient(evaluator='{"score": 0.82, "explanation": "grounded"}')
    agent = EvaluatorAgent(client, model="m")
    result = agent.evaluate("q", "answer", [_rc("ctx")])
    assert result.score == 0.82
    assert result.explanation == "grounded"


def test_evaluator_without_an_explanation_reports_none():
    client = FakeChatClient(evaluator='{"score": 1.0, "explanation": null}')
    result = EvaluatorAgent(client, model="m").evaluate("q", "answer", [_rc("ctx")])
    assert result.score == 1.0
    assert result.explanation == ""


def test_evaluator_handles_unparseable_output():
    client = FakeChatClient(evaluator="totally not json")
    agent = EvaluatorAgent(client, model="m")
    result = agent.evaluate("q", "answer", [_rc("ctx")])
    # Unparseable output is not a quality judgement: no fabricated 0.0 score.
    assert result.score is None
    assert result.status == "invalid"
    assert not result.ok
