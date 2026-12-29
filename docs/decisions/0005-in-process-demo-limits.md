# 0005: Demo limits live in process or in Postgres; no Redis

**Status:** Accepted (2026-11-10).

**Decision.**
- Demo mode enforces a per-client token bucket, a global daily budget of live
  pipeline runs, each client's share of it, a query-length cap, a `top_k` cap, and
  operator-only ingestion.
- The token buckets are held in process memory. The daily counters live in Postgres
  when a database is configured, as on the demo, and in process otherwise
  ([ADR 0008](0008-postgres-persistence-design.md)).
- The client is identified by an address that the trusted edge sets:
  `CF-Connecting-IP` on Render, elsewhere the hop that the trusted proxy appended to
  `X-Forwarded-For`. The left-most value there is client-controlled, so it is never
  used.

**Rationale.**
- Render Free runs exactly one instance, so in-process state is correct there.
- Upstash switches to pay-as-you-go once a card is added. Redis would add a
  cost risk and an extra dependency for no benefit.

**Consequences.**
- A restart resets the token buckets, and without a database the daily counters too.
  A restart can't be triggered by visitors, and the provider's own quota still bounds
  total use.
- With more than one instance, the token buckets would count per instance.
