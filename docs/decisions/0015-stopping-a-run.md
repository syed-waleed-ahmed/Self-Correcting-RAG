# 0015: A run ends with its time limit or with its reader

**Status:** Accepted (2026-12-28). Implemented in 0.8.0. Replaces the last consequence of
[0009](0009-sse-stage-streaming.md).

**Context.**
- A `/query` had no time limit as a whole: each of up to seven calls had its own timeout,
  retries and fallback models.
- When a visitor closed the page, the run went on and used up quota for nobody (ADR 0009).
- Every open stream held one of the server's 40 pool threads, so waiting visitors could
  keep `/health` from being answered.

**Decision.**
- Each run has a `RunControl` with a deadline (`SCRAG_QUERY_TIMEOUT_S`, 60 s;
  `SCRAG_AGENT_TIMEOUT_S`, 90 s). The LLM client asks it before every call and every wait,
  and gives a call no more than the time that is left.
- Closing a stream cancels its run. It stops before the next LLM call; one that is already
  on its way can't be taken back.
- Retries are our own: the provider SDK could wait for minutes without knowing the deadline.
- Streams are served by the event loop and hold no pool thread.

**Consequences.**
- "Stop" in the UI is simply closing the request.
- A stopped run is not refunded and not saved to the history, even if it was stopped during
  its last call.
- A run that is out of time ends with `run_timeout` (504), or with the best draft so far. A
  draft that could not be checked any more is returned as unchecked, also by the agent.
