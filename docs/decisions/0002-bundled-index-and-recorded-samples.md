# 0002: The image contains the sample index and recorded answers

- **Status:** accepted
- **Date:** 2026-11-10

## Context

Free hosts lose their local disk at every restart and sleep when nobody visits. Free model quotas allow a few
dozen answers a day. The public demo still has to work for its first visitor.

## Decision

- The Docker build creates the index of the sample documents and stores it in the image with the embedding
  model.
- `scripts/record_samples.py` runs the real pipeline for eight sample questions and stores the answers with a
  fingerprint of the documents.
- The API returns a recorded answer only while that fingerprint matches its index.
- Recorded and repeated answers are labelled with `cached`, `cached_at` and `cache_source`. The web UI shows
  the date and offers a live run.

## Consequences

- Sample questions need no database and no model quota.
- Every recorded answer is the result of a real run.
- After a change in the documents, the recorded answers are ignored until they are recorded again.
