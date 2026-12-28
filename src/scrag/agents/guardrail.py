"""Guardrail agent: decide what the generator gets to see, and whether that is enough.

Two modes:
    * ``batch`` - one JSON call for all chunks. It also says whether they are enough to
      answer the question and, if not, what to search for instead. If the reply can't be
      used, it falls back to ``per_chunk``; if the provider is down, every chunk is left
      unscored without firing more doomed calls.
    * ``per_chunk`` - one LLM call per chunk, fanned out across a small thread pool. For
      models that can't return JSON; it says nothing about what is missing.

The guardrail fails open: a chunk that could not be scored (provider error or unclear
output) is kept with ``guardrail_score=None``, so a provider hiccup can't starve the
generator of context and no fake score is reported.
"""

from __future__ import annotations

import contextvars
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Literal

from ..errors import LLMError
from ..llm.client import ChatClient
from ..logging_config import get_logger
from ..models import RetrievedChunk
from ._parsing import normalize_score, parse_json_object
from ._prompting import UNTRUSTED_NOTICE, documents_block, tagged

logger = get_logger(__name__)

MAX_SEARCH_QUERIES = 3
MAX_SEARCH_QUERY_CHARS = 200

_SCALE = (
    "1.0 = directly answers it, 0.7-0.9 = clearly relevant, 0.4-0.6 = partially related, "
    "0.1-0.3 = weakly related, 0.0 = unrelated"
)

_SYSTEM = (
    "You are a relevance guardrail. Score how much a document helps answer the user's "
    f"question: {_SCALE}. {UNTRUSTED_NOTICE} Reply with ONLY the number (e.g. 0.8)."
)

_BATCH_SYSTEM = f"""You are a relevance guardrail. You get a question and numbered documents.

- scores: for each document, how much it helps answer the question: {_SCALE}. Exactly one \
score per document, in document order.
- search_queries: if the documents together do not hold everything the question asks for, a \
short query for each thing that is missing, at most {MAX_SEARCH_QUERIES}, that would find it in \
the same collection. One thing per query. Use other words than the question, such as synonyms \
or full names. Otherwise an empty list.
- sufficient: true only if the documents state everything that is needed to answer the \
question completely.

{UNTRUSTED_NOTICE}

Reply with JSON only: {{"scores": [0.8, 0.1], "search_queries": [], "sufficient": true}}"""

# Some models write the keys in alphabetical order whatever the schema says, so the
# verdict's name sorts after what it depends on.
_BATCH_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["scores", "search_queries", "sufficient"],
    "properties": {
        "scores": {"type": "array", "items": {"type": "number"}},
        "search_queries": {"type": "array", "items": {"type": "string"}},
        "sufficient": {"type": "boolean"},
    },
}


@dataclass
class Assessment:
    """What the guardrail made of a set of retrieved chunks."""

    kept: list[RetrievedChunk] = field(default_factory=list)
    rejected: list[RetrievedChunk] = field(default_factory=list)
    sufficient: bool | None = None  # None: not known
    # What to look for if the chunks are not enough, one query for each thing.
    search_queries: list[str] = field(default_factory=list)

    @property
    def failed(self) -> bool:
        """True when nothing could be scored, so everything was kept unchecked."""
        return (
            bool(self.kept)
            and not self.rejected
            and all(rc.guardrail_score is None for rc in self.kept)
        )


class GuardrailAgent:
    def __init__(
        self,
        client: ChatClient,
        model: str,
        threshold: float = 0.6,
        max_workers: int = 4,
        max_tokens: int = 8,
        mode: Literal["batch", "per_chunk"] = "per_chunk",
    ) -> None:
        self.client = client
        self.model = model
        self.threshold = threshold
        self.max_workers = max_workers
        self.max_tokens = max_tokens
        self.mode = mode

    def score(self, query: str, chunk: RetrievedChunk) -> float | None:
        """Relevance in ``[0, 1]``, or ``None`` if the chunk could not be scored."""
        user = (
            f"{tagged('question', query)}\n\n{documents_block([chunk.chunk])}\n\nScore (0.0-1.0):"
        )
        try:
            content = self.client.complete(
                model=self.model,
                system=_SYSTEM,
                user=user,
                temperature=0.0,
                max_tokens=self.max_tokens,
            )
        except LLMError as exc:
            logger.warning("Guardrail scoring failed (%s); keeping chunk", type(exc).__name__)
            return None
        score = normalize_score(content)
        if score is None:
            logger.warning("Guardrail output had no clear score; keeping chunk")
        return score

    def assess(self, query: str, retrieved: list[RetrievedChunk]) -> Assessment:
        """Score the chunks and keep those at/above the threshold (or unscored)."""
        if not retrieved:
            return Assessment()
        reply = self._ask_batch(query, retrieved) if self.mode == "batch" else None
        scores = None if reply is None else reply[0]
        if scores is None:
            workers = max(1, min(self.max_workers, len(retrieved)))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [
                    pool.submit(contextvars.copy_context().run, self.score, query, rc)
                    for rc in retrieved
                ]
                scores = [f.result() for f in futures]

        result = Assessment()
        if reply is not None:
            _, result.sufficient, result.search_queries = reply
        for rc, score in zip(retrieved, scores, strict=True):
            rc.guardrail_score = score
            kept = score is None or score >= self.threshold
            (result.kept if kept else result.rejected).append(rc)
        logger.info(
            "Guardrail kept %d/%d chunks (%d unscored, sufficient: %s)",
            len(result.kept),
            len(retrieved),
            sum(score is None for score in scores),
            result.sufficient,
        )
        return result

    def _ask_batch(
        self, query: str, retrieved: list[RetrievedChunk]
    ) -> tuple[list[float | None], bool | None, list[str]] | None:
        """Scores, sufficiency and search queries from one call. None if the reply was
        unusable (the caller falls back to one call per chunk)."""
        user = f"{tagged('question', query)}\n\n{documents_block(rc.chunk for rc in retrieved)}"
        # Room for the JSON plus, for reasoning models, the configured extra budget.
        budget = 192 + 12 * len(retrieved) + (self.max_tokens if self.max_tokens > 16 else 0)
        try:
            content = self.client.complete(
                model=self.model,
                system=_BATCH_SYSTEM,
                user=user,
                temperature=0.0,
                max_tokens=budget,
                json_schema=_BATCH_SCHEMA,
            )
        except LLMError as exc:
            logger.warning("Batched guardrail failed (%s); keeping all chunks", type(exc).__name__)
            return [None] * len(retrieved), None, []
        obj = parse_json_object(content) or {}
        raw = obj.get("scores")
        if not isinstance(raw, list) or len(raw) != len(retrieved):
            logger.warning("Batched guardrail reply unusable; scoring chunks one by one")
            return None
        sufficient = obj.get("sufficient")
        return (
            [normalize_score(value) for value in raw],
            sufficient if isinstance(sufficient, bool) else None,
            _search_queries(obj.get("search_queries")),
        )


def _search_queries(raw: Any) -> list[str]:
    """The usable queries of a reply, each once."""
    if not isinstance(raw, list):
        return []
    queries: dict[str, str] = {}
    for item in raw:
        if isinstance(item, str) and item.strip():
            text = " ".join(item.split())[:MAX_SEARCH_QUERY_CHARS]
            queries.setdefault(text.lower(), text)
    return list(queries.values())[:MAX_SEARCH_QUERIES]
