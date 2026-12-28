"""Score parsing and agent failure classification."""

from __future__ import annotations

import pytest

from scrag.agents._parsing import normalize_score
from scrag.agents.evaluator import EvaluatorAgent
from scrag.agents.generator import GeneratorAgent
from scrag.agents.guardrail import GuardrailAgent
from scrag.errors import LLMError
from scrag.models import Chunk, RetrievedChunk

from .conftest import FakeChatClient


def _rc(text: str) -> RetrievedChunk:
    return RetrievedChunk(chunk=Chunk(id="x", source="s.txt", text=text, position=0), score=0.5)


# --- score normalization ------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("0.8", 0.8),
        (".75", 0.75),
        ("85%", 0.85),
        ("Score: 85 %", 0.85),
        ("8/10", 0.8),
        ("7.5 / 10", 0.75),
        ("9 out of 10", 0.9),
        ("0.9 out of 1", 0.9),
        ("0.8. It covers 2 of the 3 points", 0.8),
        (0.00001, 0.00001),  # str() of it is "1e-05", whose first number is 1
        ("1e-05", 0.00001),
        (1, 1.0),
        (0, 0.0),
    ],
)
def test_normalize_score_formats(text, expected):
    assert normalize_score(text) == pytest.approx(expected)


@pytest.mark.parametrize(
    "text",
    ["", "no number here", "3/0", None, True, float("nan")]
    # Not on this scale: "3" may be 3 of 10, and must not count as full marks.
    + [3, "3", "8", "150%", "12/10", "1.7", "-0.5"]
    + ["Chunk 1: 0.2", "between 0.2 and 0.6"],  # which one?
)
def test_an_unclear_score_stays_unknown(text):
    assert normalize_score(text) is None


# --- evaluator failure classification ----------------------------------------
def test_evaluator_llm_failure_is_not_a_low_score():
    agent = EvaluatorAgent(FakeChatClient(evaluator=LLMError("provider down")), model="m")
    result = agent.evaluate("q", "answer", [_rc("ctx")])
    assert result.status == "error"
    assert result.score is None
    assert not result.ok


# --- guardrail fails open without fabricating scores --------------------------
def test_guardrail_failure_keeps_chunk_without_fake_score():
    agent = GuardrailAgent(
        FakeChatClient(guardrail=LLMError("boom")), model="m", threshold=0.6, max_workers=1
    )
    kept = agent.assess("q", [_rc("x")]).kept
    assert len(kept) == 1
    assert kept[0].guardrail_score is None  # not a made-up 1.0


def test_guardrail_unparseable_output_keeps_chunk():
    agent = GuardrailAgent(
        FakeChatClient(guardrail="I cannot score this"), model="m", threshold=0.6, max_workers=1
    )
    kept = agent.assess("q", [_rc("x")]).kept
    assert len(kept) == 1
    assert kept[0].guardrail_score is None


# --- generator receives evaluator feedback -------------------------------------
def test_generator_includes_evaluator_feedback_on_retry():
    client = FakeChatClient(generator="revised")
    GeneratorAgent(client, model="m").generate(
        "q", [_rc("ctx")], previous_answer="old answer", feedback="cite the source"
    )
    prompt = client.prompts_for("generator")[0]
    assert "old answer" in prompt
    assert "cite the source" in prompt


def test_generator_first_attempt_has_no_feedback_block():
    client = FakeChatClient(generator="first")
    GeneratorAgent(client, model="m").generate("q", [_rc("ctx")])
    assert "<review>" not in client.prompts_for("generator")[0]


# --- reasoning-model output hygiene ----------------------------------------------
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("0.8", "0.8"),
        ("<think>the chunk mentions 0.2 things</think>0.9", "0.9"),
        ("<THINK>\nmulti\nline\n</THINK>\n\nFinal answer.", "Final answer."),
        ("<think>cut off at the token limit", ""),
        (
            "reasoning whose opening tag was in the prompt\n</think>\n\nFinal answer.",
            "Final answer.",
        ),
        ("reasoning only</think>", ""),
        ("Qwen writes <think> before it answers.", "Qwen writes <think> before it answers."),
        ("It uses <think> and </think> tags.", "It uses <think> and </think> tags."),
    ],
)
def test_strip_reasoning(raw, expected):
    from scrag.llm.client import strip_reasoning

    assert strip_reasoning(raw) == expected


def test_guardrail_token_budget_is_configurable():
    client = FakeChatClient(guardrail="0.9")
    agent = GuardrailAgent(client, model="m", max_tokens=256, max_workers=1)
    assert agent.max_tokens == 256
    assert agent.assess("q", [_rc("x")]).kept[0].guardrail_score == 0.9
