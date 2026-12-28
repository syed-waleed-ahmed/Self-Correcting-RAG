"""Backend-agnostic vector store tests: persistence, refresh and concurrency.

Every test runs against the NumPy store and, when ``faiss-cpu`` is installed,
the FAISS store.
"""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from scrag.errors import IndexIncompatibleError
from scrag.models import Chunk
from scrag.vectorstore import create_vector_store
from scrag.vectorstore._persistence import GENERATIONS_DIR, POINTER_FILE, read_pointer
from scrag.vectorstore.numpy_store import NumpyVectorStore

DIM = 4


def _faiss_store(path):
    pytest.importorskip("faiss")
    from scrag.vectorstore.faiss_store import FaissVectorStore

    return FaissVectorStore(dim=DIM, path=path)


@pytest.fixture(params=["numpy", "faiss"])
def make_store(request):
    factory = (
        (lambda path: NumpyVectorStore(dim=DIM, path=path))
        if request.param == "numpy"
        else _faiss_store
    )
    return factory


def _chunks(prefix: str, n: int) -> list[Chunk]:
    return [
        Chunk(id=f"{prefix}{i}", source=f"{prefix}.txt", text=f"{prefix} {i}") for i in range(n)
    ]


def _vectors(n: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).random((n, DIM), dtype=np.float32) + 0.01


def test_save_writes_generation_and_pointer(make_store, tmp_path):
    store = make_store(tmp_path)
    store.replace(_vectors(3), _chunks("a", 3))
    store.save()

    generation = read_pointer(tmp_path)
    assert generation == store.generation
    meta = json.loads((tmp_path / GENERATIONS_DIR / generation / "meta.json").read_text())
    assert meta["count"] == 3
    assert meta["dim"] == DIM

    reloaded = make_store(tmp_path)
    assert reloaded.load() is True
    assert len(reloaded) == 3
    assert reloaded.generation == generation


def test_only_recent_generations_are_kept(make_store, tmp_path):
    store = make_store(tmp_path)
    for i in range(5):
        store.replace(_vectors(2, seed=i), _chunks(f"g{i}", 2))
        store.save()
    remaining = list((tmp_path / GENERATIONS_DIR).iterdir())
    assert len(remaining) == 2
    assert store.generation in {p.name for p in remaining}


def test_refresh_picks_up_index_saved_by_another_process(make_store, tmp_path):
    """Simulates two API workers sharing an index directory."""
    worker_a, worker_b = make_store(tmp_path), make_store(tmp_path)
    worker_a.replace(_vectors(2), _chunks("old", 2))
    worker_a.save()
    worker_b.load()

    worker_a.replace(_vectors(5, seed=1), _chunks("new", 5))
    worker_a.save()

    assert worker_b.refresh_if_stale() is True
    assert len(worker_b) == 5
    assert worker_b.refresh_if_stale() is False  # already current
    assert worker_a.refresh_if_stale() is False  # its own save is not "stale"


def test_an_index_can_be_read_again_whatever_characters_its_text_has(make_store, tmp_path):
    # JSON keeps U+0085, U+2028 and U+2029 as they are, and str.splitlines() breaks at them.
    texts = ["next\x85line", "line\u2028separator", "paragraph\u2029separator", "a\r\nb\rc\nd\x0be"]
    store = make_store(tmp_path)
    store.replace(
        _vectors(4), [Chunk(id=str(i), source="a.txt", text=text) for i, text in enumerate(texts)]
    )
    store.save()

    reloaded = make_store(tmp_path)
    assert reloaded.load() is True
    assert [chunk.text for chunk in reloaded.snapshot()[1]] == texts


def test_refresh_without_any_persisted_index_is_noop(make_store, tmp_path):
    assert make_store(tmp_path).refresh_if_stale() is False


def test_dangling_pointer_raises_incompatible(make_store, tmp_path):
    (tmp_path / POINTER_FILE).write_text("00000000000000000001-deadbeef")
    with pytest.raises(IndexIncompatibleError):
        make_store(tmp_path).load()


def test_corrupt_pointer_raises_incompatible(make_store, tmp_path):
    (tmp_path / POINTER_FILE).write_text("../../etc")
    with pytest.raises(IndexIncompatibleError):
        make_store(tmp_path).load()


def test_backend_mismatch_is_rejected(tmp_path):
    store = NumpyVectorStore(dim=DIM, path=tmp_path)
    store.replace(_vectors(1), _chunks("a", 1))
    store.save()
    meta_path = tmp_path / GENERATIONS_DIR / store.generation / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["backend"] = "faiss"
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(IndexIncompatibleError):
        NumpyVectorStore(dim=DIM, path=tmp_path).load()


# --- the embedding model of an index ------------------------------------------------------
@pytest.fixture(params=["numpy", "faiss"])
def open_index(request, settings):
    """Opens the configured index as a server with that embedding model would."""
    if request.param == "faiss":
        pytest.importorskip("faiss")

    def open_with(model: str):
        update = {"embedding_model": model, "embedding_dim": DIM, "vector_backend": request.param}
        return create_vector_store(settings.model_copy(update=update))

    return open_with


def _save_index(store) -> Path:
    store.replace(_vectors(2), _chunks("a", 2))
    store.save()
    return store.path / GENERATIONS_DIR / store.generation / "meta.json"


def test_an_index_of_another_embedding_model_is_refused(open_index):
    old = open_index("all-MiniLM-L6-v2")
    _save_index(old)
    new = open_index("BAAI/bge-small-en-v1.5")  # vectors of the same size
    for read in (new.load, new.refresh_if_stale):
        with pytest.raises(IndexIncompatibleError, match="(?s)all-MiniLM-L6-v2.*Re-ingest"):
            read()
    assert len(new) == 0

    _save_index(new)  # rebuilt
    assert open_index("BAAI/bge-small-en-v1.5").load() is True
    with pytest.raises(IndexIncompatibleError):
        old.refresh_if_stale()
    assert len(old) == 2  # keeps serving what it has


def test_both_names_of_an_embedding_model_mean_the_same_index(open_index):
    short, full = "all-MiniLM-L6-v2", "sentence-transformers/all-MiniLM-L6-v2"
    for made_with, opened_with in ((short, full), (full, short)):
        _save_index(open_index(made_with))
        assert open_index(opened_with).load() is True


def test_an_index_that_does_not_name_its_embedding_model_still_loads(open_index):
    meta_path = _save_index(open_index("all-MiniLM-L6-v2"))
    meta = json.loads(meta_path.read_text())
    named = meta.pop("embedding_model")
    assert named == "all-MiniLM-L6-v2"
    meta_path.write_text(json.dumps(meta))  # as written before 0.8
    store = open_index("BAAI/bge-small-en-v1.5")
    assert store.load() is True and len(store) == 2


def test_legacy_flat_layout_still_loads(tmp_path):
    """Indexes written before 0.2 (files directly in index_dir) remain readable."""
    chunks = _chunks("legacy", 2)
    np.save(tmp_path / "vectors.npy", np.eye(2, DIM, dtype="float32"))
    (tmp_path / "chunks.jsonl").write_text(
        "".join(c.model_dump_json() + "\n" for c in chunks), encoding="utf-8"
    )
    store = NumpyVectorStore(dim=DIM, path=tmp_path)
    assert store.load() is True
    assert len(store) == 2
    assert store.search(np.array([1, 0, 0, 0], dtype="float32"), 1)[0].chunk.id == "legacy0"


def test_snapshot_round_trips_through_replace(make_store, tmp_path):
    store = make_store(tmp_path)
    store.replace(_vectors(3), _chunks("a", 3))
    vectors, chunks = store.snapshot()
    other = make_store(tmp_path / "other")
    other.replace(vectors, chunks)
    query = _vectors(1, seed=9)
    assert [r.chunk.id for r in other.search(query, 3)] == [
        r.chunk.id for r in store.search(query, 3)
    ]


def test_replace_validates_shapes(make_store, tmp_path):
    store = make_store(tmp_path)
    with pytest.raises(ValueError):
        store.replace(_vectors(2), _chunks("a", 3))


def test_searches_never_observe_a_mixed_index(make_store, tmp_path):
    """Concurrent replace() must be atomic from the point of view of search()."""
    store = make_store(tmp_path)
    generations = [(_vectors(50, seed=s), _chunks(p, 50)) for s, p in ((1, "a"), (2, "b"))]
    store.replace(*generations[0])

    finished = threading.Event()

    def write() -> None:
        try:
            for i in range(200):
                store.replace(*generations[i % 2])
        finally:
            finished.set()

    def read() -> set[str]:
        """The generations that the searches found, "ab" if one found both."""
        query = _vectors(1, seed=7)
        found = set()
        while not finished.is_set():
            found.add("".join(sorted({r.chunk.id[0] for r in store.search(query, 10)})))
        return found

    with ThreadPoolExecutor(max_workers=5) as pool:
        readers = [pool.submit(read) for _ in range(4)]
        pool.submit(write).result()
        found = set().union(*(reader.result() for reader in readers))
    assert found <= {"a", "b"}
