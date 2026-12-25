"""BM25, Reciprocal Rank Fusion and the hybrid retriever."""

from __future__ import annotations

import pytest

from scrag import sparse
from scrag.models import Chunk
from scrag.retriever import HybridRetriever, Retriever
from scrag.sparse import BM25Index, reciprocal_rank_fusion, tokenize
from scrag.vectorstore.numpy_store import NumpyVectorStore

from .conftest import FAKE_DIM, FakeEmbedder


def test_tokenize_keeps_compounds_and_their_parts():
    tokens = tokenize("The X-Request-ID header and demo_budget_exhausted code")
    assert "x-request-id" in tokens
    assert {"request", "id", "demo_budget_exhausted", "budget"} <= set(tokens)
    assert "the" not in tokens and "and" not in tokens  # stopwords dropped


def test_the_tokens_of_english_text_have_no_surprises():
    text = (
        "The index isn’t rebuilt — see X-Request-ID (v0.7.4), C++, 10² or ½ of Word™, "
        "“e.g.” 1\ufe0f\u20e3 👩\u200d💻 end_to_end…"
    )
    # Symbols, superscripts, fractions and emoji only separate words.
    assert " ".join(tokenize(text)) == (
        "index isn t rebuilt see x-request-id x request id v0.7.4 v0 7 4 c 10 word"
        " e.g e g 1 end_to_end end end"
    )


def test_words_with_accents_or_combining_marks_stay_whole():
    assert tokenize("Größe, ÉTÉ; kích thước") == ["größe", "été", "kích", "thước"]
    assert tokenize("Gro\u0308ße") == ["größe"]  # as some PDF files spell it
    assert tokenize("हिन्दी में") == ["हिन्दी", "में"]
    assert tokenize("کتاب\u200cها") == tokenize("کتابها")  # typed with an invisible joiner or not
    assert tokenize("бизнес-план") == ["бизнес-план", "бизнес", "план"]
    assert BM25Index(["Die Straße ist gesperrt."]).top("Größe", 1) == []


def test_text_with_every_character_does_not_fill_the_memory(monkeypatch):
    kinds = sparse._Kinds()
    monkeypatch.setattr(sparse, "_KINDS", kinds)
    ideographs = "".join(map(chr, range(0x4E00, 0x4E00 + 20_000)))
    assert len(tokenize(ideographs)) == 19_999  # pairs, also of characters that were not kept
    assert len(kinds) == kinds.MAX_KEPT


@pytest.mark.parametrize(
    ("question", "other", "answer"),
    [
        ("размер рюкзака", "Доставка занимает два дня.", "Размер рюкзака указан на бирке."),
        ("μέγεθος σακιδίου", "Η παράδοση διαρκεί δύο μέρες.", "Το ΜΈΓΕΘΟΣ σακιδίου είναι 30."),
        ("بیگ کا سائز", "ترسیل میں دو دن لگتے ہیں۔", "بیگ کا سائز لیبل پر ہے۔"),
        ("حجم الحقيبة", "يستغرق التوصيل يومين.", "حجم الحقيبة مكتوب على الملصق."),
        ("बैग का आकार", "डिलीवरी में दो दिन लगते हैं।", "बैग का आकार लेबल पर है।"),
        ("背包尺寸", "送货需要两天。", "背包尺寸写在标签上。"),
        ("リュックのサイズ", "配送には二日かかります。", "リュックのサイズはラベルにあります。"),
        ("ขนาดกระเป๋า", "การจัดส่งใช้เวลาสองวัน", "ดูขนาดกระเป๋าบนฉลาก"),
        ("배낭 크기", "배송은 이틀 걸립니다.", "배낭의 크기는 라벨에 있습니다."),
    ],
    ids=["Russian", "Greek", "Urdu", "Arabic", "Hindi", "Chinese", "Japanese", "Thai", "Korean"],
)
def test_bm25_finds_the_words_of_the_question_in_every_script(question, other, answer):
    assert [row for row, _ in BM25Index([other, answer]).top(question, 2)] == [1]


def test_text_without_spaces_is_indexed_in_character_pairs():
    assert tokenize("背包尺寸。") == ["背包", "包尺", "尺寸"]
    assert tokenize("人々 二〇二六") == ["人々", "二〇", "〇二", "二六"]
    assert tokenize("ที่นี่") == ["ที่นี่"]  # two letters, each with its vowel and tone marks
    index = BM25Index(["包子很好吃。", "我有一只猫。"])
    assert index.top("背包", 2) == []  # one shared character is not a match
    assert [row for row, _ in index.top("猫", 2)] == [1]  # a word of one character


def test_latin_words_and_numbers_next_to_another_script_are_still_found():
    # No space separates them, and before other scripts were indexed these already matched.
    assert tokenize("使用Docker部署") == ["使用", "docker", "部署"]
    for text in ("Docker를 쓴다", "الـDocker", "docker用x-request-id", "в Dockerе"):
        assert "docker" in tokenize(text)
    assert "x-request-id" in tokenize("docker用x-request-id")
    assert tokenize("2024г.") == ["2024", "г"]


def test_bm25_prefers_rare_exact_terms():
    index = BM25Index(
        [
            "the evaluator scores answers",
            "error code demo_budget_exhausted means the budget is spent",
            "answers and scores and answers",
        ]
    )
    best, _ = index.top("which code is demo_budget_exhausted", 1)[0]
    assert best == 1


def test_bm25_ignores_unknown_terms_and_empty_index():
    assert BM25Index(["alpha beta"]).top("gamma", 5) == []
    assert BM25Index([]).top("anything", 5) == []


def test_bm25_length_normalization_with_b_zero_ignores_length():
    short, long = "rare", "rare " + "filler " * 50
    with_norm = BM25Index([short, long], b=0.75).scores("rare")
    without = BM25Index([short, long], b=0.0).scores("rare")
    assert with_norm[0] > with_norm[1]
    assert without[0] == pytest.approx(without[1])


def test_reciprocal_rank_fusion_math():
    fused = reciprocal_rank_fusion([[7, 8], [8, 9]], k=60)
    assert fused[8] == pytest.approx(1 / 62 + 1 / 61)
    assert fused[7] == pytest.approx(1 / 61)
    assert fused[9] == pytest.approx(1 / 62)
    assert max(fused, key=lambda i: fused[i]) == 8  # in both lists: wins


def _store(tmp_path, texts):
    embedder = FakeEmbedder()
    chunks = [Chunk(id=f"c{i}", source=f"d{i}.txt", text=t) for i, t in enumerate(texts)]
    store = NumpyVectorStore(dim=FAKE_DIM, path=tmp_path)
    store.replace(embedder.embed(texts), chunks)
    return embedder, store


TEXTS = [
    "rag retrieval generation context answer",
    "guardrail agent filter context",
    "embedding vector retrieval",
    # No fake-vocabulary words: invisible to the fake dense embedder.
    "configure SCRAG_RRF_K to tune fusion smoothing",
]


def test_hybrid_finds_identifier_that_dense_misses(tmp_path):
    embedder, store = _store(tmp_path, TEXTS)
    query = "what does SCRAG_RRF_K tune"
    dense_ids = [r.chunk.id for r in Retriever(embedder, store).retrieve(query, 2)]
    hybrid = HybridRetriever(embedder, store).retrieve(query, 2)
    assert "c3" not in dense_ids
    assert hybrid[0].chunk.id == "c3"
    assert hybrid[0].keyword_score is not None
    assert hybrid[0].fusion_score is not None


def test_hybrid_reports_true_cosine_scores(tmp_path):
    embedder, store = _store(tmp_path, TEXTS)
    query = "guardrail agent filter"
    dense = {r.chunk.id: r.score for r in Retriever(embedder, store).retrieve(query, 4)}
    for rc in HybridRetriever(embedder, store).retrieve(query, 4):
        assert rc.score == pytest.approx(dense[rc.chunk.id])


def test_hybrid_keyword_index_follows_store_changes(tmp_path):
    embedder, store = _store(tmp_path, TEXTS)
    retriever = HybridRetriever(embedder, store)
    assert retriever.retrieve("zebra", 1)[0].keyword_score is None  # nothing matches
    revision = store.versioned_snapshot()[0]

    store.add(embedder.embed(["zebra crossing"]), [Chunk(id="z", source="z.txt", text="zebra")])

    assert store.versioned_snapshot()[0] > revision
    top = retriever.retrieve("zebra", 1)[0]
    assert top.chunk.id == "z"
    assert top.keyword_score is not None


def test_hybrid_on_empty_store_returns_nothing(tmp_path):
    store = NumpyVectorStore(dim=FAKE_DIM, path=tmp_path)
    assert HybridRetriever(FakeEmbedder(), store).retrieve("anything") == []
