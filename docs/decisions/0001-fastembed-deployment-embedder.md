# 0001: fastembed runs the embedding model in deployment

- **Status:** accepted
- **Date:** 2026-11-10

## Context

The free host for the API has 512 MB of memory and a tenth of a CPU core. The usual library for the embedding
model, sentence-transformers, loads PyTorch. Measured with the same model, `all-MiniLM-L6-v2`:

| Backend | Peak memory | Time for a query |
| --- | --- | --- |
| fastembed (ONNX) | 211 MB | 3.0 ms |
| sentence-transformers (PyTorch) | 428 MB | 12.3 ms |

Both give the same vectors: the cosine similarity was 1.00000 on every test text.

## Decision

- `SCRAG_EMBEDDING_BACKEND` selects the library. `auto`, the default, uses fastembed if it is installed.
- The Docker image installs fastembed and no PyTorch.

## Consequences

- An index works with either library.
- PyTorch remains available for local use through the `local` extra.
- CI runs the image with 512 MB and fails if it needs more than 450 MB.
