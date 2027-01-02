# 0006: pgvector is used for uploads only

- **Status:** accepted
- **Date:** 2026-11-10

## Context

The vectors of the sample documents could be stored in PostgreSQL. But the demo is meant to work without a
database ([0002](0002-bundled-index-and-recorded-samples.md)), and a vector table alone would need a schema,
migrations and connections.

## Decision

- The sample documents stay in an index in files, inside the image.
- Uploads are in PostgreSQL anyway, so their vectors are stored there with pgvector.

## Consequences

- Questions about the sample documents never depend on the database.
- Uploads are available to every server that uses the same database.
- There are two ways to search. The results are combined when a question covers both.
