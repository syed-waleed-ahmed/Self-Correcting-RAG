# 0009: Streams report stages, not the words of an answer

- **Status:** accepted
- **Date:** 2026-11-10

## Context

An answer takes several seconds: a search, a check of the passages, a draft, a check of the draft and perhaps
a correction. A spinner would hide the part that makes SCRAG different. Chat applications usually stream an
answer word by word. Here, a first draft can be rejected and replaced.

## Decision

- `POST /query/stream` and `POST /agent/run/stream` send Server-Sent Events: `progress` for each stage, then
  `result` with the same body as the endpoint without a stream, or `error` with its status.
- The words of a draft are not streamed.
- Validation, limits and session checks happen before the stream starts and keep their usual status codes.
- While a stage takes long, a comment line every 15 seconds keeps proxies from closing the connection.

## Consequences

- A reader sees what happens and how long each stage took, and never an answer that is withdrawn later.
- The answer appears all at once.
- The browser reads the stream with `fetch`, because `EventSource` can't send a POST request.
- Closing the stream stops the run ([0015](0015-stopping-a-run.md)).
