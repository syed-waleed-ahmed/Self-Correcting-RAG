"""Optional second look at the retrieved chunks with a cross-encoder.

Retrieval compares a question with chunks that were embedded without knowing it. A
cross-encoder reads the question and a chunk together, which is more exact and far too
slow for a whole corpus, so it only puts the best candidates in order. Off by default
(``SCRAG_RERANK_MODEL``): it is a second model in memory, and every search waits for it.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Protocol

from .logging_config import get_logger
from .models import RetrievedChunk
from .retriever import SupportsRetrieve

logger = get_logger(__name__)


class Reranker(Protocol):
    def scores(self, query: str, texts: list[str]) -> list[float]:
        """How well each text answers ``query``; higher is better, on any scale."""


class FastEmbedReranker:
    """A cross-encoder run by ``fastembed`` (ONNX Runtime), loaded on first use."""

    def __init__(
        self, model_name: str, *, cache_dir: str | None = None, threads: int | None = None
    ) -> None:
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.threads = threads
        self._model: Any = None
        self._load_lock = threading.Lock()

    def scores(self, query: str, texts: list[str]) -> list[float]:
        if self._model is None:
            with self._load_lock:
                if self._model is None:
                    self._model = self._load()
        # Small batches: ONNX Runtime keeps the memory that the largest one needed.
        return [float(score) for score in self._model.rerank(query, texts, batch_size=8)]

    def _load(self) -> Any:
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
        except ImportError as exc:
            raise RuntimeError(
                "Reranking requires fastembed. Install it with:\n"
                '    pip install "self-correcting-rag[onnx]"'
            ) from exc
        logger.info("Loading reranking model %s", self.model_name)
        return TextCrossEncoder(self.model_name, cache_dir=self.cache_dir, threads=self.threads)


class RerankingRetriever:
    """Takes ``candidates`` chunks from ``inner`` and returns the best after reranking."""

    def __init__(self, inner: SupportsRetrieve, reranker: Reranker, candidates: int = 20) -> None:
        self.inner = inner
        self.reranker = reranker
        self.candidates = candidates
        self.default_top_k: int = getattr(inner, "default_top_k", 5)
        self.mode = f"{inner.mode}+rerank"

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        k = top_k or self.default_top_k
        found = self.inner.retrieve(query, max(k, self.candidates))
        if len(found) < 2:
            return found
        start = time.perf_counter()
        try:
            scores = self.reranker.scores(query, [rc.chunk.text for rc in found])
        except Exception:  # noqa: BLE001 - the order of the retrieval is still a good one
            logger.warning("Reranking failed; keeping the order of the retrieval", exc_info=True)
            return found[:k]
        logger.debug("Reranked %d chunks in %.3fs", len(found), time.perf_counter() - start)
        scored = [
            rc.model_copy(update={"rerank_score": score})
            for rc, score in zip(found, scores, strict=True)
        ]
        return sorted(scored, key=lambda rc: rc.rank_key, reverse=True)[:k]


def without_reranking(retriever: SupportsRetrieve) -> SupportsRetrieve:
    """The retriever below, for results that are merged with others before reranking."""
    return retriever.inner if isinstance(retriever, RerankingRetriever) else retriever
