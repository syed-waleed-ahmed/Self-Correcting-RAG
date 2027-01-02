# 0010: Prometheus metrics, optional tracing and the cost of each answer

- **Status:** accepted
- **Date:** 2026-11-10

## Context

An answer takes several model calls, and free plans limit requests and tokens. It matters where they go. A
hosted monitoring service would need one more account.

## Decision

- **Metrics:** `GET /metrics` reports requests, stages, outcomes, model calls, tokens, tools, the answer cache
  and jobs for Prometheus. Labels never contain anything a user wrote, so their number stays limited. On the
  public demo, only the operator can read them.
- **Cost:** every answer reports its model calls, its tokens by model and the time of each stage. A price is
  shown only if prices are configured in `SCRAG_LLM_PRICES`.
- **Tracing:** OpenTelemetry is an optional extra and off by default. Traces cover the request, each stage,
  each model call and each tool.

## Consequences

- Monitoring costs nothing and needs no account. `docker compose --profile observability up` starts a local
  Prometheus.
- To keep traces, you need a collector of your own.
- Metrics belong to one process. Several worker processes would need the multiprocess mode of Prometheus.
