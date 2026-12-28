"""The optional cross-encoder on top of retrieval."""

from __future__ import annotations

import sys
import types

import pytest

from scrag import container as container_module
from scrag.config import Settings
from scrag.container import build_reranker
from scrag.models import Chunk, RetrievedChunk
from scrag.reranker import FastEmbedReranker, RerankingRetriever, without_reranking

from .conftest import FakeChatClient, make_client, make_container


class ListRetriever:
    mode = "hybrid"

    def __init__(self, texts: list[str]) -> None:
        self.texts = texts
        self.asked: list[int | None] = []

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        self.asked.append(top_k)
        return [
            RetrievedChunk(
                chunk=Chunk(id=text, source="s", text=text), score=0.5, fusion_score=1 / (60 + i)
            )
            for i, text in enumerate(self.texts[:top_k])
        ]


class LengthReranker:
    """Prefers short texts."""

    def scores(self, query: str, texts: list[str]) -> list[float]:
        return [-float(len(text)) for text in texts]


def test_the_best_of_the_candidates_are_returned_in_the_new_order():
    inner = ListRetriever(["aaaa", "bbb", "cc", "d", "never a candidate"])
    retriever = RerankingRetriever(inner, LengthReranker(), candidates=4)
    found = retriever.retrieve("q", 2)
    assert inner.asked == [4] and retriever.mode == "hybrid+rerank"
    assert [rc.chunk.text for rc in found] == ["d", "cc"]
    assert found[0].rank_key == found[0].rerank_score == -1.0
    assert found[0].fusion_score == 1 / 63  # what retrieval said stays visible
    assert len(retriever.retrieve("q", 10)) == 5  # never fewer than asked for


def test_a_failing_model_leaves_the_order_of_the_retrieval():
    class Broken:
        def scores(self, query, texts):
            raise RuntimeError("no model file")

    found = RerankingRetriever(ListRetriever(["a", "b", "c"]), Broken()).retrieve("q", 2)
    assert [rc.chunk.text for rc in found] == ["a", "b"] and found[0].rerank_score is None


def test_reranking_is_off_unless_a_model_is_set(settings, sample_chunks):
    assert build_reranker(settings) is None
    container = make_container(settings, sample_chunks, FakeChatClient())
    assert container.retriever.mode == "hybrid"
    assert container.reranked(container.retriever) is container.retriever


def test_a_configured_model_reorders_what_the_api_returns(settings, sample_chunks, monkeypatch):
    monkeypatch.setattr(container_module, "build_reranker", lambda _: LengthReranker())
    container = make_container(settings, sample_chunks, FakeChatClient())
    assert without_reranking(container.retriever).mode == "hybrid"
    with make_client(container) as client:
        body = client.post("/api/v1/search", json={"query": "what is rag", "top_k": 2}).json()
    shortest = sorted((chunk.text for chunk in sample_chunks), key=len)[:2]
    assert body["retrieval_mode"] == "hybrid+rerank"
    assert [chunk["text"] for chunk in body["chunks"]] == shortest
    assert body["chunks"][0]["rerank_score"] == -len(shortest[0])


def test_fastembed_loads_the_model_once_and_on_first_use(monkeypatch):
    loads: list[dict] = []

    class TextCrossEncoder:
        def __init__(self, name, cache_dir=None, threads=None):
            loads.append({"name": name, "cache_dir": cache_dir, "threads": threads})

        def rerank(self, query, documents, batch_size):
            return (float(len(text)) for text in documents)

    module = types.ModuleType("fastembed.rerank.cross_encoder")
    module.TextCrossEncoder = TextCrossEncoder  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fastembed", types.ModuleType("fastembed"))
    monkeypatch.setitem(sys.modules, "fastembed.rerank", types.ModuleType("fastembed.rerank"))
    monkeypatch.setitem(sys.modules, "fastembed.rerank.cross_encoder", module)
    settings = Settings(_env_file=None, rerank_model="a/model", embedding_threads=1)
    reranker = build_reranker(settings)
    assert isinstance(reranker, FastEmbedReranker) and loads == []
    assert reranker.scores("q", ["a", "bb"]) == [1.0, 2.0] == reranker.scores("q", ["a", "bb"])
    assert loads == [{"name": "a/model", "cache_dir": None, "threads": 1}]


def test_a_missing_fastembed_says_how_to_install_it(monkeypatch):
    monkeypatch.setitem(sys.modules, "fastembed.rerank.cross_encoder", None)
    with pytest.raises(RuntimeError, match=r"self-correcting-rag\[onnx\]"):
        FastEmbedReranker("a/model").scores("q", ["a"])
