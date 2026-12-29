# 0015: A run ends with its time limit or with its reader

**Status:** Accepted (2026-12-28), implemented in 0.8.0.

**Context.**
- A timeout for each LLM call doesn't limit a run: it makes up to seven calls, each with its
  own retries and fallback models.
- A run that goes on after its visitor has closed the page uses up quota for nobody.
- A stream that holds one of the server's 40 pool threads while it waits can keep `/health`
  from being answered.

**Decision.**
- Each run has a `RunControl` with a deadline (`SCRAG_QUERY_TIMEOUT_S`, 60 s;
  `SCRAG_AGENT_TIMEOUT_S`, 90 s). The LLM client asks it before every call and every wait,
  and gives a call no more than the time that is left.
- Closing a stream cancels its run. It stops before the next LLM call; one that is already
  on its way can't be taken back.
- Retries are our own: the provider SDK can wait for minutes without knowing the deadline.
- Streams are served by the event loop and hold no pool thread.

**Consequences.**
- "Stop" in the UI is simply closing the request.
- A stopped run is not refunded and not saved to the history, even if it was stopped during
  its last call.
- A run that is out of time ends with `run_timeout` (504), or with the best draft so far. A
  draft that could not be checked any more is returned as unchecked, also by the agent.
