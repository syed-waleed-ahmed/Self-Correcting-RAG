"""Embedder backends and dimension checks, without loading a model."""

from __future__ import annotations

import re
import sys
import threading
import time
import types

import numpy as np
import pytest

from scrag import embeddings
from scrag.chunking import Chunker
from scrag.config import Settings
from scrag.embeddings import (
    FastEmbedEmbedder,
    SentenceTransformerEmbedder,
    create_embedder,
    embed_checked,
)
from scrag.errors import EmbeddingDimensionError

from .conftest import FakeEmbedder


@pytest.fixture
def fake_sentence_transformers(monkeypatch):
    """Install a stand-in ``sentence_transformers`` module reporting 768 dims."""

    class FakeModel:
        def __init__(self, name: str) -> None:
            self.name = name

        def get_embedding_dimension(self) -> int:
            return 768

        def encode(self, texts, **_):
            return np.ones((len(texts), 768), dtype="float32")

    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = FakeModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)


def test_model_dimension_mismatch_fails_fast(fake_sentence_transformers):
    embedder = SentenceTransformerEmbedder(model_name="big-model", dim=384)
    with pytest.raises(EmbeddingDimensionError, match="SCRAG_EMBEDDING_DIM=768"):
        embedder.embed(["hello"])
    # The mismatched model must not be cached as if it were valid.
    with pytest.raises(EmbeddingDimensionError):
        embedder.embed(["hello again"])


def test_matching_model_dimension_works(fake_sentence_transformers):
    embedder = SentenceTransformerEmbedder(model_name="big-model", dim=768)
    assert embedder.embed(["a", "b"]).shape == (2, 768)


def test_embed_checked_rejects_wrong_row_count():
    class ShortEmbedder(FakeEmbedder):
        def embed(self, texts):
            return super().embed(texts[:-1])

    with pytest.raises(EmbeddingDimensionError):
        embed_checked(ShortEmbedder(), ["a", "b"], expected_dim=ShortEmbedder().dim)


# --- fastembed -----------------------------------------------------------------------
@pytest.fixture
def fake_fastembed(monkeypatch):
    """Install a stand-in ``fastembed`` module; returns a record of how it was used."""
    used = types.SimpleNamespace(loads=[], load_seconds=0.0, batch_size=None)

    class FakeTextEmbedding:
        def __init__(self, model_name, cache_dir=None, threads=None):
            used.loads.append({"name": model_name, "cache_dir": cache_dir, "threads": threads})
            time.sleep(used.load_seconds)

        def embed(self, texts, batch_size=None):
            used.batch_size = batch_size
            return iter(np.ones((len(texts), 384), dtype="float32"))

    module = types.ModuleType("fastembed")
    module.TextEmbedding = FakeTextEmbedding  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fastembed", module)
    return used


def test_fastembed_prefixes_short_model_names(fake_fastembed):
    embedder = FastEmbedEmbedder(model_name="all-MiniLM-L6-v2", cache_dir="/models")
    assert embedder.embed(["a", "b"]).shape == (2, 384)
    assert fake_fastembed.loads == [
        {
            "name": "sentence-transformers/all-MiniLM-L6-v2",
            "cache_dir": "/models",
            "threads": None,
        }
    ]


def test_fastembed_dimension_mismatch_fails_fast(fake_fastembed):
    with pytest.raises(EmbeddingDimensionError, match="SCRAG_EMBEDDING_DIM=384"):
        FastEmbedEmbedder(dim=768).embed(["a"])


def test_fastembed_threads_reach_onnx_runtime(fake_fastembed):
    """SCRAG_EMBEDDING_THREADS is passed to fastembed (the image sets 1, see config)."""
    settings = Settings(_env_file=None, embedding_backend="fastembed", embedding_threads=1)
    create_embedder(settings).embed(["a query"])
    assert fake_fastembed.batch_size == 8  # the default batch size (see config: memory)
    # Unless told otherwise, ONNX Runtime decides.
    create_embedder(Settings(_env_file=None, embedding_backend="fastembed")).embed(["a query"])
    assert [load["threads"] for load in fake_fastembed.loads] == [1, None]


class FakeTokenizer:
    """The parts of ``tokenizers.Tokenizer`` that are used; every word is a token."""

    def __init__(self) -> None:
        self.truncation: dict[str, int] | None = {"max_length": 256}
        self.calls = 0

    def to_str(self) -> str:
        return ""

    @classmethod
    def from_str(cls, _: str) -> FakeTokenizer:
        return cls()

    def no_truncation(self) -> None:
        self.truncation = None

    def no_padding(self) -> None:
        pass

    def num_special_tokens_to_add(self, _: bool) -> int:
        return 2

    def encode(self, text: str, add_special_tokens: bool) -> types.SimpleNamespace:
        assert not add_special_tokens
        self.calls += 1
        offsets = [match.span() for match in re.finditer(r"\S+", text)]
        return types.SimpleNamespace(offsets=offsets[: (self.truncation or {}).get("max_length")])


def test_fastembed_reports_what_its_model_reads(fake_fastembed):
    embedder = FastEmbedEmbedder()
    tokenizer = FakeTokenizer()
    embedder._load = lambda: types.SimpleNamespace(  # type: ignore[method-assign]
        model=types.SimpleNamespace(tokenizer=tokenizer)
    )
    text = " ".join(f"word{i}" for i in range(5_000)) + "\n" + "x" * 25_000
    assert embedder.token_limit() == 254  # without the two special tokens
    starts = list(embedder.token_starts(text))
    assert starts[:5000] == [match.start() for match in re.finditer(r"word\S+", text)]
    assert starts[5000] == text.index("x" * 100) and starts == sorted(starts)
    # The model still cuts its own input: it can't read more.
    assert tokenizer.truncation == {"max_length": 256} and tokenizer.calls == 0


def test_a_model_without_a_known_limit_still_works(fake_fastembed):
    embedder = FastEmbedEmbedder()
    assert embedder.token_limit() is None and list(embedder.token_starts("some text")) == []
    assert Chunker(chunk_size=20, overlap=5, tokens=embedder).split("word " * 10)
    assert embedder.embed(["a"]).shape == (1, 384)


def test_concurrent_first_use_loads_the_model_once(fake_fastembed):
    """Warm-up and a visitor's request can race for the first load: one load wins."""
    fake_fastembed.load_seconds = 0.2  # long enough for the other threads to arrive meanwhile
    embedder = FastEmbedEmbedder(dim=384)
    workers = [threading.Thread(target=embedder.embed, args=(["q"],)) for _ in range(4)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(5)
    assert len(fake_fastembed.loads) == 1


@pytest.mark.parametrize(
    ("backend", "available", "expected"),
    [
        ("auto", True, FastEmbedEmbedder),
        ("auto", False, SentenceTransformerEmbedder),
        ("fastembed", False, FastEmbedEmbedder),
        ("sentence-transformers", True, SentenceTransformerEmbedder),
    ],
)
def test_create_embedder_selects_backend(monkeypatch, backend, available, expected):
    monkeypatch.setattr(embeddings, "_fastembed_available", lambda: available)
    settings = Settings(_env_file=None, embedding_backend=backend)
    assert isinstance(create_embedder(settings), expected)
