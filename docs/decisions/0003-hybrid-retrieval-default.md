# 0003: Hybrid search is the default

- **Status:** accepted
- **Date:** 2026-11-10

## Context

Vector search finds passages with a similar meaning and can miss exact terms, such as names, numbers and
identifiers. Keyword search does the opposite.

## Decision

- `SCRAG_RETRIEVAL_MODE` is `hybrid`: the 20 best passages of each search are combined with Reciprocal Rank
  Fusion (k = 60).
- A result keeps its cosine similarity as `score`, next to `keyword_score` and `fusion_score`.

## Consequences

- On hard public questions, hybrid search finds more of the evidence than vector search: 0.946 against 0.876
  and 0.399 against 0.287. The gain comes from the keyword half
  ([evaluation](../evaluation.md#hybrid-search-finds-more-on-hard-questions)).
- The keyword index (BM25) is kept in memory and rebuilt when the documents change, which suits small and
  medium collections. Uploads use the full-text search of PostgreSQL instead
  ([0008](0008-postgres-persistence-design.md)).
- Words are recognised in every script. Text without spaces between words is indexed in pairs of characters.
  The list of ignored words is English.
- `dense` remains available as a setting, and `scrag eval --mode` compares the two.
