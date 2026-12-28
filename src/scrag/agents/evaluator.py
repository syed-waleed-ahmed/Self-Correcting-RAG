"""Evaluator agent: check an answer claim by claim against the documents it was given.

The model lists the answer's factual claims and the documents that state each one. The
score is then counted here, as the share of supported claims: asked for a grade directly,
models give round numbers that say little about what is wrong.

An evaluation has a ``status`` as well as a score. ``"error"`` (the evaluator could not be
reached) and ``"invalid"`` (its reply could not be used) carry ``score=None``: they say
nothing about answer quality and must not be treated as a low grade. An answer that
declines, because the documents don't hold the answer, has nothing to score either; it is
``abstained``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from ..errors import LLMError
from ..llm.client import ChatClient
from ..logging_config import get_logger
from ..models import Claim, EvaluationStatus, RetrievedChunk
from ._parsing import parse_json_object
from ._prompting import UNTRUSTED_NOTICE, documents_block, tagged

logger = get_logger(__name__)

# Explanations are fed back to the generator on retries, so keep them bounded.
MAX_EXPLANATION_CHARS = 1000
MAX_MISSING_CHARS = 200

_SYSTEM = f"""You are an evaluator. You check an answer against numbered documents.

- claims: every factual claim the answer makes, one entry per fact, in the order of the \
answer. For each:
  - claim: the claim in a few words, copied from the answer where possible.
  - documents: the numbers of the documents that state it. Judge by what a document says, \
not by the numbers the answer cites. An empty list if no document states it.
  - supported: true only if those documents state it or it follows directly from them. \
False if they say something else, or if you know it only from elsewhere.
  Saying that the documents do not cover something is not a claim.
- missing: what the question asks for and the answer does not give, as a short search \
query. An empty string if nothing is missing.
- question_answered: whether the answer gives at least part of what the question asks for. \
False if it only says that it is not sure or that the documents do not cover it.

{UNTRUSTED_NOTICE}

Reply with JSON only: {{"claims": [{{"claim": "the fee is 500 EUR", "documents": [2], \
"supported": true}}], "missing": "", "question_answered": true}}"""

# Some models write the keys in alphabetical order whatever the schema says, so the names
# are chosen to put each verdict after the claim and the evidence it depends on.
_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["claims", "missing", "question_answered"],
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["claim", "documents", "supported"],
                "properties": {
                    "claim": {"type": "string"},
                    "documents": {"type": "array", "items": {"type": "integer"}},
                    "supported": {"type": "boolean"},
                },
            },
        },
        "missing": {"type": "string"},
        "question_answered": {"type": "boolean"},
    },
}

# How the generator declines, plus common paraphrases of "the context doesn't say".
_DECLINES = re.compile(
    r"not sure|i don['\u2019]t know|i do not know|cannot (?:answer|determine|find)|"
    r"can['\u2019]t (?:answer|determine|find)|could not find|couldn['\u2019]t find|"
    r"(?:does not|doesn['\u2019]t|do not|don['\u2019]t) "
    r"(?:answer|cover|contain|mention|specify|say|state|provide|include)|"
    r"no (?:relevant )?information|not (?:mentioned|provided|specified|stated|included|covered)",
    re.IGNORECASE,
)


# What such a sentence is about; "the insurance does not cover pets" is a claim.
_THE_DOCUMENTS = re.compile(
    r"\b(?:documents?|passages?|context|sources?|excerpts?|information)\b", re.IGNORECASE
)


def declines(answer: str) -> bool:
    """Whether an answer says that the documents don't contain (all of) the answer."""
    return bool(_DECLINES.search(answer))


def rank(
    *, score: float | None, abstained: bool, missing: str, threshold: float
) -> tuple[int, float, bool]:
    """Orders the answers to one question, best last.

    One that passes, one with most of its claims supported, one that declines, the others,
    and one that was not checked. Of two that are equally well supported, the one that
    leaves nothing out is better.
    """
    if abstained:
        return 2, 0.0, not missing
    if score is None:
        return 0, 0.0, not missing
    if score >= threshold:
        return 4, score, not missing
    return (3 if score > 0.5 else 1), score, not missing


@dataclass(frozen=True)
class Evaluation:
    score: float | None
    explanation: str
    status: EvaluationStatus = "ok"
    claims: list[Claim] = field(default_factory=list)
    missing: str = ""  # what the question asks for and the answer lacks, as a search query
    abstained: bool = False
    model: str | None = None  # that judged: a fallback model may have

    @property
    def ok(self) -> bool:
        """True when this evaluation says something about the answer."""
        return self.status == "ok"

    def passes(self, threshold: float) -> bool:
        return self.score is not None and self.score >= threshold


class EvaluatorAgent:
    def __init__(self, client: ChatClient, model: str, max_tokens: int | None = None) -> None:
        self.client = client
        self.model = model
        self.max_tokens = max_tokens

    def evaluate(self, query: str, answer: str, chunks: list[RetrievedChunk]) -> Evaluation:
        user = (
            f"{documents_block(rc.chunk for rc in chunks)}\n\n"
            f"{tagged('question', query)}\n\n{tagged('answer', answer)}"
        )
        try:
            content = self.client.complete(
                model=self.model,
                system=_SYSTEM,
                user=user,
                temperature=0.0,
                max_tokens=self.max_tokens,
                json_schema=_SCHEMA,
            )
        except LLMError as exc:
            logger.warning(
                "Evaluator call failed (%s); answer left unevaluated", type(exc).__name__
            )
            return Evaluation(
                score=None,
                explanation="The evaluator was unavailable, so the answer was not evaluated.",
                status="error",
            )
        verdict = _read_verdict(content, answer, len(chunks))
        if verdict is None:
            logger.warning("The evaluator's reply could not be used")
            return Evaluation(
                score=None,
                explanation="The evaluator's output could not be read as a verdict.",
                status="invalid",
                model=getattr(content, "model", None),
            )
        claims, missing, abstained = verdict
        supported = sum(claim.supported for claim in claims)
        return Evaluation(
            score=None if abstained else supported / len(claims),
            explanation=_explain(claims, missing, abstained, answer)[:MAX_EXPLANATION_CHARS],
            claims=claims,
            missing=missing,
            abstained=abstained,
            model=getattr(content, "model", None),
        )


def _read_verdict(
    content: str, answer: str, documents: int
) -> tuple[list[Claim], str, bool] | None:
    """The claims, what is missing, and whether the answer leaves the question open; None
    if the reply is unusable."""
    obj = parse_json_object(content)
    if obj is None:
        return None
    raw_claims, answered = obj.get("claims"), obj.get("question_answered")
    if not isinstance(raw_claims, list) or not isinstance(answered, bool):
        return None
    claims = []
    for raw in raw_claims:
        if not isinstance(raw, dict) or not isinstance(raw.get("supported"), bool):
            return None
        numbers = raw.get("documents")
        sources = sorted(
            {
                number
                for number in (numbers if isinstance(numbers, list) else [])
                if isinstance(number, int) and 1 <= number <= documents
            }
        )
        text = str(raw.get("claim") or "").strip()
        if text:
            # Support has to come from somewhere: without a document it is an opinion.
            supported = raw["supported"] and bool(sources)
            claims.append(Claim(text=text, supported=supported, documents=sources))
    missing = " ".join(str(obj.get("missing") or "").split())[:MAX_MISSING_CHARS]
    # "The documents do not say" is sometimes listed as a claim of its own.
    facts = [c for c in claims if not (_THE_DOCUMENTS.search(c.text) and declines(c.text))]
    if not facts:
        if not answered or (claims and declines(answer)):
            return [], missing, True
        return None  # an answer without a single claim: the evaluator overlooked it
    # What else it says may be true, but it is not what was asked: never a pass.
    open_question = not answered and (declines(answer) or any(c.supported for c in facts))
    return facts, missing, open_question


def _explain(claims: list[Claim], missing: str, abstained: bool, answer: str) -> str:
    unsupported = [claim.text for claim in claims if not claim.supported]
    if abstained:
        text = (
            "The answer says that the documents do not cover the question."
            if declines(answer)
            else "The answer does not give what the question asks for."
        )
        if unsupported:
            text += f" Not supported: {'; '.join(unsupported)}."
    else:
        if unsupported:
            text = (
                f"{len(claims) - len(unsupported)} of {len(claims)} claims are supported by the "
                f"documents. Not supported: {'; '.join(unsupported)}."
            )
        elif len(claims) == 1:
            text = "The answer's one claim is supported by the documents."
        else:
            text = f"All {len(claims)} claims are supported by the documents."
    return f"{text} Missing: {missing}." if missing else text
