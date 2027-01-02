# 0015: A run ends with its time limit or with its reader

- **Status:** accepted
- **Date:** 2026-12-28

## Context

A run makes up to seven model calls, each with retries and fallback models, so a time limit for a single call
doesn't limit the run. A run that continues after its visitor has left uses quota for nobody.

## Decision

- Every run has a deadline: `SCRAG_QUERY_TIMEOUT_S`, 60 seconds, or `SCRAG_AGENT_TIMEOUT_S`, 90 seconds. The
  model client checks it before each call and each wait, and gives a call only the time that is left.
- Closing a stream cancels its run before the next model call.
- SCRAG does its own retries, because those of the provider's library don't know the deadline.
- Streams are served by the event loop and don't occupy a thread, so health checks are answered even while
  many streams are open.

## Consequences

- The **Stop** button of the web UI simply closes the request.
- A model call that is already on its way can't be taken back.
- A stopped run counts towards the daily limit and isn't saved.
- A run without time left returns its best draft, or the error `run_timeout` (504). A draft that couldn't be
  checked is returned as unchecked.
