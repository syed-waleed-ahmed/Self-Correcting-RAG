# 0003: Hybrid retrieval is the default

**Status:** Accepted (2026-11-10).

**Decision.**
- `SCRAG_RETRIEVAL_MODE=hybrid` is the default.
- Dense and BM25 candidates (a pool of 20 from each) are fused with Reciprocal
  Rank Fusion (k = 60).
- Results keep their true cosine `score` and add `fusion_score` and
  `keyword_score`.

**Evidence (2026-12-28).**
- On harder public questions hybrid is clearly better: it finds 0.946 of the
  evidence instead of 0.876 (SQuAD 2.0) and 0.399 instead of 0.287
  (MultiHop-RAG).
- On the 60-question golden set at k = 5 the two can't be told apart: both have a
  recall of 0.992, and hybrid's lead in MRR (0.969 against 0.950) is two
  questions.
- It costs no noticeable time: a search takes a few milliseconds in both modes.

See [docs/evaluation.md](../evaluation.md).

**Consequences.**
- BM25 is in-process and rebuilt when the store's revision changes. That is
  fine for small and medium corpora.
- The tokenizer recognises words in every script. Text without spaces between
  words (Chinese, Japanese, Thai) is indexed in pairs of neighbouring
  characters, which needs no dictionary. The stop words are English only.
- Uploads live in Postgres, where full-text search takes the place of BM25
  ([ADR 0008](0008-postgres-persistence-design.md)).
- Dense-only mode remains available.
