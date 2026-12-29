# Load testing

How the API behaves under load, measured with [Locust](https://locust.io)
(`loadtests/`). Every number here comes from a recorded run; the raw CSVs of
the CI runs are kept as workflow artifacts.

The numbers are from 10 and 11 November 2026, from before release 0.8.0, with an ordinary
answer of three LLM calls. An answer that searches again or needs a second draft takes
more calls, and that is not measured here.

## Method

- **No real LLM.** The server's `SCRAG_LLM_BASE_URL` points at
  `loadtests/mock_llm.py`, an OpenAI-compatible stand-in that answers each
  agent in the shape it expects after a fixed **300 ms** per call (about a
  hosted model's response time). Load tests therefore never spend a provider's
  quota, and they measure this server, not the provider's rate limits.
- **The real code path.** Retrieval embeds every query with the deployment
  embedder (fastembed, ONNX) and runs hybrid BM25 + dense search over the
  bundled sample index; a live answer makes the same three LLM calls as
  production (batched guardrail, generator, evaluator).
- **Profiles** (`loadtests/locustfile.py`):
  - `Visitor`, a busy visitor with 1-3 s between actions. The mix: health 1,
    demo info 2, retrieval-only search 4, recorded sample answer 4, live
    question 1 (a unique question, so it misses every cache).
  - `DemoVisitor`, the same mix at a reading pace (10-20 s), each user from
    its own client address.
  - `Flooder`, one abusive client (one address) sending `/search` as fast as
    it can over `FLOOD_CONNECTIONS` concurrent connections.
- **Summaries** come from `loadtests/summarize.py`. Latencies are client-side,
  including the 300 ms LLM wait where there is one.

## Capacity (local, demo mode off)

One `scrag serve` process (uvicorn, one worker, Python 3.10) on a 12-thread
AMD laptop CPU, with no rate limits. Two minutes per step.

| Users | Requests | Failures | Req/s | Search median / p95 | Sample answer median / p95 | Live answer median / p95 | Health p95 |
| ---: | ---: | ---: | ---: | --- | --- | --- | ---: |
| 20 | 1,140 | 0 | 9.6 | 10 / 18 ms | 6 / 10 ms | 950 / 970 ms | 8 ms |
| 100 | 5,602 | 0 | 47.1 | 11 / 25 ms | 7 / 20 ms | 950 / 980 ms | 12 ms |
| 300 | 16,275 | 0 | 135.6 | 29 / 410 ms | 20 / 390 ms | 1,000 / 1,400 ms | 270 ms |

- **No request failed** at any step.
- **A live answer costs about 35 ms of server time** on top of its three LLM
  calls. Warm breakdown: retrieval 4-5 ms, then about 310 ms for each LLM
  stage.
- **The knee is between 100 and 300 users** (50-135 requests/s). Medians stay
  low but p95 latency grows tenfold as requests queue in the single process.

## Abuse: one flooding client (local, demo mode on)

The same machine, with a demo-mode server running the production protections:
- 6 requests/min per client on the expensive endpoints, burst 3;
- a flood guard of 120/min per client, burst 60;
- a large daily budget, only so that the budget can't end a run.

Each run is 3 minutes: 30 `DemoVisitor`s, each from its own address, plus one
abusive client flooding over 8 concurrent connections from a single address
(`FLOOD_CONNECTIONS=8`). "No guard" disables only the flood guard, by setting
its limit impossibly high.

**Flooding `/search`** (an endpoint with its own rate limit):

| Run | Flood req/s | Flood requests served | Visitor search median / p95 | Sample answer median / p95 | Live answer median / p99 | Visitor failures |
| --- | ---: | ---: | --- | --- | --- | ---: |
| No flooder | n/a | n/a | 11 / 26 ms | 7 / 18 ms | 950 / 980 ms | 0 |
| No guard | 697 | 20 of 124,360 | 35 / 72 ms | 21 / 60 ms | 990 / 3,300 ms | 0 |
| With guard | 709 | 20 of 126,136 | 46 / 100 ms | 32 / 100 ms | 980 / 1,100 ms | 0 |

**Flooding `GET /demo`** (no rate limit of its own, like every GET endpoint):

| Run | Flood req/s | Flood requests served | Visitor search median / p95 | Sample answer median / p95 | Live answer median / p99 | Visitor failures |
| --- | ---: | ---: | --- | --- | --- | ---: |
| No guard | 901 | all 160,900 | 28 / 69 ms | 21 / 42 ms | 970 / 1,100 ms | 0 |
| With guard | 1,551 | 417 of 277,140 | 19 / 27 ms | 15 / 22 ms | 950 / 980 ms | 0 |

What this shows:
- **No visitor request failed in any run, and none was rate limited.** Each
  visitor has its own address and its own buckets.
- **The per-endpoint rate limit contains a flood on the endpoints it covers.**
  Of about 125,000 flood requests to `/search`, 20 got through: the burst of 3
  plus 6 a minute.
  - The flood guard adds nothing measurable there. A refusal costs about the
    same from either layer, because most of a request's cost is HTTP handling,
    not routing.
- **The guard matters on endpoints without their own limit.**
  - Without it, the flooding client got all 160,900 `/demo` responses (900 a
    second).
  - With it, the client got 417 (its burst of 60 plus 120 a minute), the rest
    were refused in 3 ms, and visitors' p95 latencies went back to about the
    no-flood baseline.
  - On the deployed demo, those endpoints include the database-backed reads of
    sessions, documents, jobs and history, so the guard also protects the free
    database's compute.
- **A contained flood still slows everyone else.** It roughly tripled
  visitors' median retrieval latency in the `/search` runs, and the medians
  stay above baseline with the guard too. One Python process can't fully
  isolate a busy connection; volumetric protection belongs at the edge.

## Free-tier container (CI)

The `Load test` workflow (`.github/workflows/load-test.yml`) builds the
deployment image and runs it with `--memory 512m` and `--cpus 0.1`, Render Free's
allowance, and once with a whole CPU for comparison. It records memory before and
after each run (process memory and page cache separately), the cgroup's peak, whether
the container was OOM-killed and the runner's CPU model, and writes every table to the
job summary. It runs manually and on pull requests that change the load tests or the
image.

| Profile | Req/s | Failures | Search median / p95 | Sample answer median / p95 | Live answer median / p95 |
| --- | ---: | ---: | --- | --- | --- |
| 0.1 CPU, 10 `Visitor`s ([run 42840085231](https://github.com/syed-waleed-ahmed/Self-Correcting-RAG/actions/runs/42840085231)) | 5.0 | 0 | 7 / 120 ms | 3 / 38 ms | 1,000 / 1,200 ms |
| 1 CPU, 20 `Visitor`s ([run 42829377689](https://github.com/syed-waleed-ahmed/Self-Correcting-RAG/actions/runs/42829377689)) | 9.8 | 0 | 3 / 5 ms | 1 / 2 ms | 990 / 1,000 ms |
| 0.1 CPU, 10 `DemoVisitor`s + 1 flood connection (same run) | 354 | 0 (visitors) | 83 / 390 ms | 49 / 290 ms | 1,111 / 2,200 ms |

The second and third row were measured with one ONNX Runtime thread per core, the first
with the one thread that the image uses ([below](#one-onnx-runtime-thread-on-a-cpu-quota-host)).

- **At Render Free's 0.1 CPU, the real image serves a busy 10-user load without a
  failure.** Throughput is set by the users' think time, retrieval takes single-digit
  milliseconds, and a live answer costs little more than its three 300 ms LLM calls.
- **The single flood connection got 14 of 42,068 requests served** (its burst
  of 3 plus 6 a minute), with no visitor errors.
- **Memory peaks at 237 to 239 MiB of 512** while serving, of which 214 to 222 MiB are
  process memory
  ([run 42833040513](https://github.com/syed-waleed-ahmed/Self-Correcting-RAG/actions/runs/42833040513)).
- **Ten users acting every 1-3 s are far busier than the demo's real traffic,**
  whose rate limit allows each visitor 6 expensive requests a minute.

## Embedding in batches of 8

ONNX Runtime keeps the memory its largest batch needed, so one batch of long chunks
sets the size of the process for good. Measured locally (process memory, one full
ingest of the 29-chunk corpus; each run took about 0.5 s):

| Embedding batch size | 4 | **8 (the default)** | 16 | 32 |
| --- | ---: | ---: | ---: | ---: |
| Memory added by the ingest, never released | +36 MB | **+65 MB** | +137 MB | +229 MB |

This matters on the demo, where the job worker embeds every visitor upload at runtime.
The workflow measures such an ingest at 0.1 CPU and 512 MB
([run 42833040513](https://github.com/syed-waleed-ahmed/Self-Correcting-RAG/actions/runs/42833040513)):

| Batch size | Process memory before | After one runtime ingest | Peak (cgroup) | OOM-killed |
| --- | ---: | ---: | ---: | --- |
| 32 | 199 MiB | 431 MiB (+232) | 438 MiB | no |
| **8 (the default)** | 205 MiB | **275 MiB (+70)** | 287 MiB | no |

With 32, one upload would take most of a 512 MB instance. With 8, a large upload still
needs only 25 embedding calls. `scripts/smoke.py` calls `/ingest` only against the demo,
where the call must be refused, so that it never re-ingests a server's corpus.

## One ONNX Runtime thread on a CPU-quota host

Embedding the query dominates `/search`. ONNX Runtime runs one thread per core by
default, and its threads spin while waiting, so a query that takes 2 ms of wall time
costs several times that in CPU. On a host that is billed or throttled by CPU time,
that is the scarce resource. Measured locally (fastembed, all-MiniLM-L6-v2, 300
queries):

| ONNX Runtime threads | CPU per query | Wall per query | CPU / wall for 8 long chunks |
| --- | ---: | ---: | --- |
| one per core | 12.5 ms | 2.1 ms | 656 / 107 ms |
| **1** | **3.2 ms** | 3.1 ms | **331** / 321 ms |
| 2 | 4.5 ms | 2.3 ms | 353 / 172 ms |

The deployment image therefore sets `SCRAG_EMBEDDING_THREADS=1`: about a quarter of
the CPU per query, for about 1 ms more wall time when the CPU is free. Local
development keeps ONNX Runtime's default, which is faster on an idle multi-core machine.

`--cpus 0.1` gives the container 10 ms of CPU per 100 ms. Once ten busy users' requests
need more than that in a period, they queue in steps of 100 ms, so a few milliseconds
per request decide the latency. Both settings on the same runner, back to back
([run 42840085231](https://github.com/syed-waleed-ahmed/Self-Correcting-RAG/actions/runs/42840085231),
AMD EPYC 9V74, 0.1 CPU, 512 MB, 10 busy `Visitor`s):

| ONNX Runtime threads | Req/s | Failures | Search median / p95 | Sample answer median / p95 | Live answer median / p95 |
| --- | ---: | ---: | --- | --- | --- |
| one per core (4) | 3.5 | 0 | 990 / 2,300 ms | 460 / 1,800 ms | 3,100 / 5,700 ms |
| **1 (the image)** | **5.0** | 0 | **7 / 120 ms** | **3 / 38 ms** | **1,000 / 1,200 ms** |

With one thread per core, the result also depends on the runner's CPU: the same profile
had a search median of 21 ms in run 42829377689 and of 1,200 ms in run 42833040513. The
workflow keeps both settings, so a regression shows up as the two rows converging.

## Running it

```bash
pip install -e ".[load]"
python loadtests/mock_llm.py --port 8090 --latency-ms 300 &
SCRAG_LLM_API_KEY=mock SCRAG_LLM_BASE_URL=http://127.0.0.1:8090/v1 scrag serve --port 8000 &
locust -f loadtests/locustfile.py --headless -u 20 -r 5 -t 2m \
    --host http://127.0.0.1:8000 --csv out/capacity Visitor
python loadtests/summarize.py out/capacity_stats.csv out/capacity_failures.csv
```

For the abuse profile, start the server with `SCRAG_DEMO_MODE=true`,
`SCRAG_FORWARDED_IP_HEADER=x-forwarded-for` and a large
`SCRAG_DEMO_DAILY_QUERY_BUDGET` (so the budget doesn't end the run), then run
`DemoVisitor Flooder` with `FLOOD_CONNECTIONS` set.

Never point a load test at the public demo: it runs on free tiers, and
[SECURITY.md](../SECURITY.md) puts load testing it out of scope.
