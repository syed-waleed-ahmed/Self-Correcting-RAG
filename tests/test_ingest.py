"""Ingestion tests: incremental upsert, dedup, and failure handling."""

from __future__ import annotations

import numpy as np
import pytest

from scrag.chunking import Chunker
from scrag.errors import (
    DocumentsNotFoundError,
    EmbeddingDimensionError,
    IndexIncompatibleError,
    NoDocumentsError,
)
from scrag.ingest import DOC_HASH_KEY, ingest
from scrag.vectorstore.numpy_store import NumpyVectorStore

from .conftest import FAKE_DIM, FakeEmbedder


@pytest.fixture
def docs(tmp_path):
    d = tmp_path / "docs"
    d.mkdir()
    (d / "a.txt").write_text("rag combines retrieval and generation.", encoding="utf-8")
    (d / "b.md").write_text("a guardrail agent filters context.", encoding="utf-8")
    return d


@pytest.fixture
def store(tmp_path):
    return NumpyVectorStore(dim=FAKE_DIM, path=tmp_path / "index")


def _run(store, docs, reset, embedder=None):
    return ingest(
        embedder=embedder or FakeEmbedder(),
        store=store,
        chunker=Chunker(chunk_size=200, overlap=20),
        docs_dir=docs,
        reset=reset,
    )


def test_reset_rebuilds_index(store, docs):
    first = _run(store, docs, reset=True)
    second = _run(store, docs, reset=True)
    assert first.index_size == second.index_size == 2
    assert second.added_documents == 2


def test_reingest_without_reset_does_not_duplicate(store, docs):
    _run(store, docs, reset=True)
    generation = store.generation

    stats = _run(store, docs, reset=False)

    assert stats.index_size == 2
    assert stats.skipped_documents == 2
    assert stats.chunks == 0
    assert store.generation == generation  # nothing changed, nothing rewritten


def test_changed_document_replaces_its_old_chunks(store, docs):
    _run(store, docs, reset=True)
    (docs / "a.txt").write_text("an embedding maps text to a vector.", encoding="utf-8")

    stats = _run(store, docs, reset=False)

    assert (stats.updated_documents, stats.skipped_documents, stats.added_documents) == (1, 1, 0)
    texts = [c.text for c in store.snapshot()[1]]
    assert "an embedding maps text to a vector." in texts
    assert "rag combines retrieval and generation." not in texts
    assert len(store) == 2


def test_new_document_is_added_without_touching_others(store, docs):
    _run(store, docs, reset=True)
    (docs / "c.txt").write_text("vector retrieval context.", encoding="utf-8")

    stats = _run(store, docs, reset=False)

    assert (stats.added_documents, stats.skipped_documents) == (1, 2)
    assert len(store) == 3


def test_chunks_without_hash_are_refreshed(store, docs):
    """Indexes built before doc hashes existed self-heal on the next upsert."""
    _run(store, docs, reset=True)
    vectors, chunks = store.snapshot()
    for c in chunks:
        c.metadata.pop(DOC_HASH_KEY)
    store.replace(vectors, chunks)

    stats = _run(store, docs, reset=False)

    assert stats.updated_documents == 2
    assert all(DOC_HASH_KEY in c.metadata for c in store.snapshot()[1])
    assert len(store) == 2


def test_missing_docs_dir_raises_domain_error(store, tmp_path):
    with pytest.raises(DocumentsNotFoundError) as info:
        _run(store, tmp_path / "nope", reset=True)
    assert isinstance(info.value, FileNotFoundError)  # backward compatible


def test_empty_docs_dir_raises_domain_error(store, tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(NoDocumentsError) as info:
        _run(store, tmp_path / "empty", reset=True)
    assert isinstance(info.value, ValueError)  # backward compatible


def test_binary_file_is_skipped(store, docs):
    (docs / "binary.txt").write_bytes(b"\x89PNG\r\n\x1a\n\x00\xff")
    stats = _run(store, docs, reset=True)
    assert stats.documents == 2


def test_embedding_dimension_mismatch_fails_before_writing(store, docs):
    class WrongDimEmbedder(FakeEmbedder):
        def embed(self, texts):
            return np.ones((len(texts), FAKE_DIM + 1), dtype="float32")

    with pytest.raises(EmbeddingDimensionError):
        _run(store, docs, reset=True, embedder=WrongDimEmbedder())
    assert len(store) == 0
    assert store.generation is None  # nothing persisted


def test_non_finite_embeddings_rejected(store, docs):
    class NaNEmbedder(FakeEmbedder):
        def embed(self, texts):
            return np.full((len(texts), FAKE_DIM), np.nan, dtype="float32")

    from scrag.errors import EmbeddingError

    with pytest.raises(EmbeddingError):
        _run(store, docs, reset=True, embedder=NaNEmbedder())


def test_an_upsert_into_an_index_of_another_model_is_refused(docs, tmp_path):
    index = tmp_path / "index"
    old = NumpyVectorStore(FAKE_DIM, index, "model-a")
    _run(old, docs, reset=True)
    (docs / "a.txt").unlink()  # an upsert keeps what it indexed

    new = NumpyVectorStore(FAKE_DIM, index, "model-b")
    with pytest.raises(IndexIncompatibleError, match="Re-ingest"):
        _run(new, docs, reset=False)
    assert old.refresh_if_stale() is False  # the index on disk is still the old one

    assert _run(new, docs, reset=True).index_size == 1
    assert NumpyVectorStore(FAKE_DIM, index, "model-b").load() is True


def test_an_upsert_starts_from_the_newest_index_on_disk(docs, tmp_path):
    index = tmp_path / "index"
    _run(NumpyVectorStore(FAKE_DIM, index), docs, reset=True)
    (docs / "a.txt").unlink()
    stats = _run(NumpyVectorStore(FAKE_DIM, index), docs, reset=False)  # never loaded it
    assert (stats.skipped_documents, stats.index_size) == (1, 2)
