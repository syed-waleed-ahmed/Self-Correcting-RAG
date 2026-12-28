"""Text embedding abstraction.

The rest of the system depends only on the :class:`Embedder` protocol, so the
backend can be swapped (or faked in tests) without touching retrieval logic. Two
local backends run the same models: ``fastembed`` (ONNX Runtime, preferred when
installed) and ``sentence-transformers`` (PyTorch). Both are imported on the first
embedding call, so the package stays importable without either of them.

Every embedding that reaches the vector store passes through
:func:`embed_checked`, which verifies the real output shape against the
dimension the index was built with.
"""

from __future__ import annotations

import importlib.util
import threading
from abc import ABC, abstractmethod
from array import array
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np

from .errors import EmbeddingDimensionError, EmbeddingError
from .logging_config import get_logger

if TYPE_CHECKING:
    from .config import Settings

logger = get_logger(__name__)


@runtime_checkable
class Embedder(Protocol):
    """Anything that can turn text into fixed-size vectors."""

    @property
    def dim(self) -> int:
        """Dimensionality of the produced vectors."""

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return a ``(len(texts), dim)`` float32 array."""


def embed_checked(embedder: Embedder, texts: list[str], expected_dim: int) -> np.ndarray:
    """Embed ``texts`` and verify the result is a finite ``(len(texts), expected_dim)`` array."""
    vectors = np.asarray(embedder.embed(texts), dtype="float32")
    if vectors.ndim != 2 or vectors.shape[0] != len(texts):
        raise EmbeddingDimensionError(
            f"Embedder returned shape {vectors.shape} for {len(texts)} texts; "
            f"expected ({len(texts)}, {expected_dim})."
        )
    if vectors.shape[1] != expected_dim:
        raise EmbeddingDimensionError(
            f"Embedder produces {vectors.shape[1]}-dim vectors but the index expects "
            f"{expected_dim}. Set SCRAG_EMBEDDING_DIM={vectors.shape[1]} and re-ingest "
            "(POST /ingest with reset=true)."
        )
    if vectors.size and not np.isfinite(vectors).all():
        raise EmbeddingError("Embedder returned non-finite values (NaN or inf).")
    return vectors


def embed_in_batches(
    embedder: Embedder, texts: list[str], expected_dim: int, batch_size: int
) -> np.ndarray:
    """:func:`embed_checked` for many texts, ``batch_size`` at a time."""
    batches = [
        embed_checked(embedder, texts[start : start + batch_size], expected_dim)
        for start in range(0, len(texts), batch_size)
    ]
    return np.vstack(batches) if batches else np.zeros((0, expected_dim), dtype="float32")


# Characters that are tokenized at once: a whole document would need about 100 times its
# size in memory for a moment.
_TOKENIZER_SLICE = 10_000


class _LocalEmbedder(ABC):
    """An embedder that runs a model in this process, loaded on first use."""

    def __init__(self, model_name: str, dim: int, batch_size: int) -> None:
        self.model_name = model_name
        self._dim = dim
        self.batch_size = batch_size
        self._model: Any = None
        self._load_lock = threading.Lock()
        self._tokenizer: Any = None
        self._token_limit: int | None = None

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype="float32")
        return np.asarray(self._encode(self._loaded(), texts), dtype="float32")

    def token_limit(self) -> int | None:
        """How many tokens of a text the model reads: it ignores the rest without a warning."""
        self._loaded()
        return self._token_limit

    def token_starts(self, text: str) -> Sequence[int]:
        """The position in ``text`` where each of its tokens starts, in order."""
        self._loaded()
        starts, at = array("l"), 0
        while self._tokenizer is not None and at < len(text):
            end = at + _TOKENIZER_SLICE
            if end < len(text):  # between words, where it changes nothing
                end = max(text.rfind(" ", at, end), text.rfind("\n", at, end)) + 1 or end
            encoding = self._tokenizer.encode(text[at:end], add_special_tokens=False)
            starts.extend(at + start for start, _ in encoding.offsets)
            at = end
        return starts

    def _loaded(self) -> Any:
        if self._model is None:
            with self._load_lock:  # one load, even when warm-up and a request race
                if self._model is None:
                    model = self._load()
                    self._load_tokenizer(model)
                    self._model = model
        return self._model

    def _load_tokenizer(self, model: Any) -> None:
        try:
            tokenizer, limit = self._tokenizer_of(model)
            tokenizer = type(tokenizer).from_str(tokenizer.to_str())  # the model needs its own
            tokenizer.no_truncation()
            tokenizer.no_padding()
        except (AttributeError, TypeError, KeyError) as exc:  # another version, another model
            logger.warning(
                "The token limit of %s is unknown (%r): chunks are limited by characters only",
                self.model_name,
                exc,
            )
            return
        self._tokenizer = tokenizer
        self._token_limit = limit - tokenizer.num_special_tokens_to_add(False)

    @abstractmethod
    def _load(self) -> Any:
        """Load the model and check its dimension with :meth:`_check_dim`."""

    @abstractmethod
    def _tokenizer_of(self, model: Any) -> tuple[Any, int]:
        """The model's ``tokenizers.Tokenizer`` and its limit, special tokens included."""

    @abstractmethod
    def _encode(self, model: Any, texts: list[str]) -> Any:
        """The vectors of ``texts``, as an array or a list of arrays."""

    def _check_dim(self, produced: int) -> None:
        # Fail fast: silently adopting the model's dimension would only move
        # the failure to the vector store, with a worse message.
        if produced != self._dim:
            raise EmbeddingDimensionError(
                f"Embedding model {self.model_name!r} produces {produced}-dim vectors "
                f"but SCRAG_EMBEDDING_DIM={self._dim}. Set SCRAG_EMBEDDING_DIM={produced} "
                "and re-ingest."
            )


class SentenceTransformerEmbedder(_LocalEmbedder):
    """Local embedder backed by ``sentence-transformers`` (PyTorch)."""

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        dim: int = 384,
        batch_size: int = 32,
    ) -> None:
        super().__init__(model_name, dim, batch_size)

    def _load(self) -> Any:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - depends on optional stack
            raise RuntimeError(
                "The local embedder requires sentence-transformers. Install it with:\n"
                '    pip install "self-correcting-rag[local]"'
            ) from exc
        logger.info("Loading embedding model %s", self.model_name)
        model = SentenceTransformer(self.model_name)
        # sentence-transformers >=5 renamed this method; support both.
        dim_getter = getattr(
            model,
            "get_embedding_dimension",
            getattr(model, "get_sentence_embedding_dimension", None),
        )
        if callable(dim_getter) and (produced := dim_getter()):
            self._check_dim(produced)
        return model

    def _tokenizer_of(self, model: Any) -> tuple[Any, int]:
        return model.tokenizer.backend_tokenizer, int(model.max_seq_length)

    def _encode(self, model: Any, texts: list[str]) -> Any:
        return model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=False,
            show_progress_bar=False,
        )


class FastEmbedEmbedder(_LocalEmbedder):
    """Local embedder backed by ``fastembed`` (ONNX Runtime, no PyTorch).

    Runs the same sentence-transformers models with roughly half the memory of
    the torch backend, which is what makes a 512 MB hosting instance viable.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        dim: int = 384,
        batch_size: int = 32,
        cache_dir: str | None = None,
        threads: int | None = None,
    ) -> None:
        # fastembed names sentence-transformers models with their HF org prefix.
        full_name = model_name if "/" in model_name else f"sentence-transformers/{model_name}"
        super().__init__(full_name, dim, batch_size)
        self.cache_dir = cache_dir
        self.threads = threads  # ONNX Runtime threads; None = one per core

    def _load(self) -> Any:
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:  # pragma: no cover - depends on optional stack
            raise RuntimeError(
                "The fastembed backend requires fastembed. Install it with:\n"
                '    pip install "self-correcting-rag[onnx]"'
            ) from exc
        logger.info(
            "Loading embedding model %s (fastembed, threads=%s)",
            self.model_name,
            self.threads or "auto",
        )
        model = TextEmbedding(self.model_name, cache_dir=self.cache_dir, threads=self.threads)
        probe = np.asarray(next(iter(model.embed(["dimension probe"]))))
        self._check_dim(probe.shape[-1])
        return model

    def _tokenizer_of(self, model: Any) -> tuple[Any, int]:
        tokenizer = model.model.tokenizer
        return tokenizer, int(tokenizer.truncation["max_length"])

    def _encode(self, model: Any, texts: list[str]) -> Any:
        return list(model.embed(texts, batch_size=self.batch_size))


def _fastembed_available() -> bool:
    return importlib.util.find_spec("fastembed") is not None


def create_embedder(settings: Settings) -> Embedder:
    """Build the embedder selected by ``settings.embedding_backend``."""
    backend = settings.embedding_backend
    if backend == "auto":
        backend = "fastembed" if _fastembed_available() else "sentence-transformers"
    cache_dir = str(settings.embedding_cache_dir) if settings.embedding_cache_dir else None
    if backend == "fastembed":
        return FastEmbedEmbedder(
            model_name=settings.embedding_model,
            dim=settings.embedding_dim,
            batch_size=settings.embedding_batch_size,
            cache_dir=cache_dir,
            threads=settings.embedding_threads,
        )
    return SentenceTransformerEmbedder(
        model_name=settings.embedding_model,
        dim=settings.embedding_dim,
        batch_size=settings.embedding_batch_size,
    )
