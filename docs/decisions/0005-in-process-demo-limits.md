# 0005: Demo limits live in the process or in PostgreSQL, without Redis

- **Status:** accepted
- **Date:** 2026-11-10

## Context

The public demo needs limits for each visitor and for each day. Redis is the usual store for them. It would
be one more service, and its free offer turns into a paid one as soon as a card is added. The free host runs
exactly one instance of the API.

## Decision

- Limits for a minute are counted in memory.
- Limits for a day are counted in PostgreSQL if a database is configured, and otherwise in memory.
- A visitor is identified by an address that the host's proxy sets, never by a value that a client can write.

## Consequences

- No extra service is needed.
- A restart resets the limits for a minute. Without a database, it resets those for a day as well. The
  provider's own quota still limits the total.
- With several instances, each would count its own minutes. A shared store would then be needed.
