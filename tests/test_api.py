from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from anyio.to_thread import current_default_thread_limiter
from fastapi.testclient import TestClient

from scrag.api import create_app
from scrag.container import build_container
from scrag.models import Chunk
from scrag.vectorstore.numpy_store import NumpyVectorStore

from .conftest import FAKE_DIM, FakeChatClient, FakeEmbedder, make_client, make_container, verdict


def _client(settings, chat_client=None, chunks=None) -> TestClient:
    return make_client(make_container(settings, chunks, chat_client))


def test_health(settings):
    with _client(settings) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["llm_configured"] is True
    assert body["vector_backend"] == "numpy"


def test_health_answers_while_slow_requests_hold_every_thread(settings):
    with _client(settings) as client, ThreadPoolExecutor() as pool:
        assert client.portal is not None
        limiter = client.portal.call(current_default_thread_limiter)
        requests = [object() for _ in range(int(limiter.total_tokens))]
        for slow in requests:
            client.portal.call(limiter.acquire_on_behalf_of_nowait, slow)
        try:
            assert pool.submit(client.get, "/health").result(timeout=5).status_code == 200
        finally:
            for slow in requests:
                client.portal.call(limiter.release_on_behalf_of, slow)


def test_query_returns_answer(settings, sample_chunks):
    chat = FakeChatClient(
        guardrail="0.9",
        generator="a grounded answer about guardrails",
        evaluator=verdict(1.0),
    )
    with _client(settings, chat, sample_chunks) as client:
        resp = client.post("/query", json={"query": "what is a guardrail agent"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "a grounded answer about guardrails"
    assert body["attempts"] == 1
    assert len(body["used_chunks"]) > 0


def test_query_on_empty_index_returns_409(settings):
    with _client(settings, chunks=None) as client:
        resp = client.post("/query", json={"query": "hi"})
    assert resp.status_code == 409


def test_query_validation_error(settings, sample_chunks):
    with _client(settings, chunks=sample_chunks) as client:
        resp = client.post("/query", json={"query": ""})
    assert resp.status_code == 422  # pydantic min_length


def test_ingest_endpoint(settings):
    docs_dir = settings.docs_dir
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / "a.txt").write_text("rag combines retrieval and generation.", encoding="utf-8")
    (docs_dir / "b.txt").write_text("a guardrail agent filters context.", encoding="utf-8")
    with _client(settings) as client:
        resp = client.post("/ingest", json={"reset": True})
        assert resp.status_code == 200
        body = resp.json()
        assert body["documents"] == 2
        assert body["chunks"] >= 2
        assert body["index_size"] == body["chunks"]

        health = client.get("/health").json()
        assert health["index_size"] == body["index_size"]


def test_query_without_llm_returns_503(settings, sample_chunks):
    # Build a container with no chat client and no key → pipeline is None.
    settings.llm_api_key = None
    embedder = FakeEmbedder()
    store = NumpyVectorStore(dim=FAKE_DIM, path=settings.index_dir)
    store.add(embedder.embed([c.text for c in sample_chunks]), sample_chunks)
    container = build_container(settings, embedder=embedder, store=store)
    assert container.pipeline is None
    with TestClient(create_app(settings, container=container)) as client:
        resp = client.post("/query", json={"query": "hi"})
    assert resp.status_code == 503


def test_api_auth_enforced_when_token_configured(settings, sample_chunks):
    settings.api_auth_token = "s3cret"
    chat = FakeChatClient(
        guardrail="0.9",
        generator="ok",
        evaluator=verdict(1.0),
    )
    with _client(settings, chat, sample_chunks) as client:
        assert client.post("/query", json={"query": "hi"}).status_code == 401
        assert (
            client.post("/query", json={"query": "hi"}, headers={"X-API-Key": "wrong"}).status_code
            == 401
        )
        ok = client.post("/query", json={"query": "hi"}, headers={"X-API-Key": "s3cret"})
        assert ok.status_code == 200
        bearer = client.post(
            "/query",
            json={"query": "hi"},
            headers={"Authorization": "Bearer s3cret"},
        )
        assert bearer.status_code == 200
        # Health probe stays open regardless of auth.
        assert client.get("/health").status_code == 200


def test_bare_api_url_opens_the_docs(settings):
    # The README links the bare API URL.
    with _client(settings) as client:
        response = client.get("/", follow_redirects=False)
        docs = client.get("/", follow_redirects=True)
    assert response.status_code == 307
    assert response.headers["location"] == "/docs"
    assert docs.status_code == 200 and "swagger" in docs.text.lower()


def test_warm_up_loads_the_model_and_index_at_startup(settings, sample_chunks):
    import threading

    queries: list[list[str]] = []

    class RecordingEmbedder(FakeEmbedder):
        def embed(self, texts):
            queries.append(list(texts))
            return super().embed(texts)

    embedder = RecordingEmbedder()
    store = NumpyVectorStore(dim=embedder.dim, path=settings.index_dir)
    store.add(FakeEmbedder().embed([c.text for c in sample_chunks]), sample_chunks)
    container = build_container(settings, embedder=embedder, store=store)
    assert build_container(settings, embedder=FakeEmbedder()).warm_up() is None  # empty index

    with TestClient(create_app(settings, container=container)):
        for thread in threading.enumerate():
            if thread.name == "scrag-warm-up":
                thread.join(5)
    assert ["warm up"] in queries  # the startup search ran, off the request path
    assert container.warm_up() is not None


def test_sample_documents_can_be_read_but_nothing_else(settings, tmp_path):
    docs = tmp_path / "docs"
    (docs / "sub").mkdir(parents=True)
    (docs / "sub" / "a b.md").write_text("# RAG\n\nRAG retrieves.", encoding="utf-8")
    (docs / "later.md").write_text("not indexed", encoding="utf-8")
    (tmp_path / "secret.md").write_text("secret", encoding="utf-8")
    settings.docs_dir = docs
    chunks = [
        Chunk(id="1", source="sub/a b.md", text="RAG retrieves."),
        Chunk(id="2", source="removed.md", text="gone"),
    ]
    with make_client(make_container(settings, chunks, FakeChatClient())) as client:
        names = client.get("/api/v1/samples").json()
        assert names == [{"name": "removed.md"}, {"name": "sub/a b.md"}]
        body = client.get("/api/v1/samples/sub/a%20b.md").json()
        assert body == {"name": "sub/a b.md", "content": "# RAG\n\nRAG retrieves."}
        for name in ("removed.md", "later.md", "..%2Fsecret.md", "sub/..%2F..%2Fsecret.md"):
            assert client.get(f"/api/v1/samples/{name}").status_code == 404, name
