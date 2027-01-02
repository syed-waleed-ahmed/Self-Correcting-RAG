# Architecture

SCRAG is one Python package (`scrag`) with two thin front ends, a REST API and a command line tool, and
a static web UI that talks to the API. This page explains the parts and how they work together. The
reasons behind the main choices are in the [decision records](decisions/README.md).

- [Overview](#overview)
- [The path of a question](#the-path-of-a-question)
- [The agent](#the-agent)
- [Documents and the index](#documents-and-the-index)
- [Sessions, uploads and history](#sessions-uploads-and-history)
- [Time limits and cancellation](#time-limits-and-cancellation)
- [Language models](#language-models)
- [Observability](#observability)
- [Web UI](#web-ui)
- [Extending SCRAG](#extending-scrag)
- [Scaling](#scaling)
- [Project layout](#project-layout)

## Overview

```mermaid
flowchart LR
  ui[Web UI<br/>static site] --> api[REST API<br/>FastAPI]
  cli[Command line<br/>Typer] --> core
  api --> core["Container<br/>wires everything together"]
  core --> pipeline[Self-correcting pipeline]
  core --> agent[Bounded agent]
  pipeline --> retriever[Retriever<br/>BM25 + vectors]
  agent --> tools[Tools] --> retriever
  pipeline --> llm[LLM client]
  agent --> llm
  llm --> provider[(OpenAI-compatible<br/>provider)]
  retriever --> index[(Index file)]
  retriever --> pg[(Postgres + pgvector<br/>optional)]
```

`container.py` is the composition root. `build_container(settings)` creates the embedder, the vector
store, the retriever, the pipeline, the agent, the demo limits and, if a database is configured, the
persistence layer. Everything else receives what it needs, so tests replace the model and the embedder
with fakes and run offline.

## The path of a question

`pipeline.py` runs these stages for `POST /query` and `scrag query`:

| Stage | What happens | Model calls |
| --- | --- | ---: |
| Rewrite | A follow-up such as "And for students?" becomes a question of its own. Skipped for a first question | 0 or 1 |
| Retrieve | BM25 and dense search each give their best 20 passages; Reciprocal Rank Fusion merges them into the top `k` | 0 |
| Guardrail | One call scores all passages, drops those below the threshold, says whether the rest is enough, and names up to three searches for what is missing | 1 |
| Corrective search | If something is missing, the named searches run and one call grades what is new. The evaluator can also ask for it | 0 or 1 |
| Generate | The answer is written from the kept passages and cites them as `[1]`, `[2]` | 1 or 2 |
| Evaluate | Another model lists each claim with the passages that support it. Code computes the share of supported claims | 1 or 2 |

**Evidence only grows.** A passage keeps its number for the whole run, so `[2]` means the same passage
in every draft, and `used_chunks[1]` in the response.

**When the loop ends.** A draft is written again only if a claim was unsupported or the search found
something new, up to `SCRAG_MAX_SELF_CORRECT_STEPS` drafts. The best draft is returned: one that passes,
otherwise one with most of its claims supported, otherwise one that declines. A correction therefore
never replaces an answer with a worse one.

**When something fails.**

| Failure | Result |
| --- | --- |
| No passage is relevant | The run answers that the documents don't cover the question (`abstained`), without calling the generator |
| The guardrail is down | All passages are used, and the response says `guardrail_failed: true` |
| The evaluator is down | The answer is returned as `unavailable`. It is not treated as a low score, and nothing is rewritten |
| The corrective search fails | The run continues with the passages it has |
| The generator fails on the first draft | The request fails with an error. On a later draft, the best earlier one is returned |

See [ADR 0013](decisions/0013-corrective-retrieval.md) and
[ADR 0014](decisions/0014-claim-level-evaluation.md).

## The agent

`POST /agent/run` and `scrag agent` run a fixed workflow (`orchestration/workflow.py`), not an open loop:

1. **Plan.** One model call turns the task into at most four independent tool calls. An unusable plan
   falls back to one document search.
2. **Approve.** If a planned tool is marked sensitive and was not approved, the run stops and returns
   the plan (`awaiting_approval`).
3. **Execute.** The tools run in parallel, each with validated input, a timeout and an audit record.
4. **Write.** A model answers from the tool results only, and cites them.
5. **Verify.** The evaluator checks the claims. One correction is allowed, and the better answer is kept.

| Tool | What it does | Available |
| --- | --- | --- |
| `document_search` | Searches the documents in scope | Always |
| `calculator` | Arithmetic over a list of allowed operations, never `eval` | Always |
| `sql_query` | One read-only `SELECT` over an in-memory catalogue of the sample documents | Sample documents only |
| `web_fetch` | HTTPS GET from hosts that the operator has listed | Off until hosts are listed |
| `reindex_documents` | Rebuilds the index; sensitive, so it needs approval | On the demo, only the operator can approve it |

The planner never sees retrieved text or tool output, so a document can't choose a tool. Steps, model
calls and time have hard limits. See [ADR 0012](decisions/0012-bounded-agent-workflow.md) and the
[threat model](threat-model.md).

## Documents and the index

**Loading** (`loaders.py`) extracts text from TXT, Markdown, HTML, CSV, JSON, DOCX and PDF. Size, pages
and the length of the extracted text are limited while the file is read.

**Chunking** (`chunking.py`) cuts contiguous, overlapping pieces that end at sentences or table rows and
stay within 1,000 characters and the 256 tokens that the embedding model reads. Without the token limit,
the model would ignore the end of many chunks
([measured](evaluation.md#chunks-that-fit-the-embedding-model)).

**Embedding** (`embeddings.py`) runs locally, with `all-MiniLM-L6-v2` through ONNX Runtime by default.

**Storing** (`vectorstore/`) writes each index as an immutable generation and then moves one pointer.
Queries never see a half-written index, and other worker processes load the new one on their next query.
The index records its embedding model and is refused if the model in the settings differs.

`scrag ingest` rebuilds the index. With `--no-reset` it skips unchanged documents, replaces changed ones
and adds new ones.

**Keyword search** (`sparse.py`) is an in-process BM25 index that is rebuilt when the store changes. It
splits words in every script. Text without spaces, such as Chinese, Japanese or Thai, is matched by
pairs of characters.

## Sessions, uploads and history

With `SCRAG_DATABASE_URL` set, `persistence/` adds anonymous sessions, uploads, conversations, a job
queue and counters that survive a restart. Without it, questions about the indexed documents work the
same, and the session routes answer `persistence_disabled`.

- **Sessions** are 256-bit random tokens, stored only as hashes. A session and everything in it is
  deleted after a fixed time, 24 hours by default.
- **Uploads** are checked and reduced to text during the request. Only the text is stored. Chunking and
  embedding run as a job.
- **Jobs** are claimed with `FOR UPDATE SKIP LOCKED` and a lease, retried with growing pauses, and taken
  up again after a crash.
- **Search over uploads** combines pgvector with Postgres full text. The `scope` of a request chooses the
  sample documents, the session's uploads or both.
- **The database may be down.** It is never needed to start, a circuit breaker makes calls fail fast,
  and sample questions keep working.
- **No idle traffic.** Nothing polls the database without visitors, so a serverless one can sleep.

See [ADR 0008](decisions/0008-postgres-persistence-design.md).

## Time limits and cancellation

Each run has a deadline (`run_control.py`): 60 seconds for a question and 90 for an agent run by default.
The LLM client checks it before every call and every wait. When the time is up, the best draft so far is
returned, or `run_timeout` if there is none.

Closing a stream cancels its run before the next model call. That is how Stop works in the web UI. See
[ADR 0015](decisions/0015-stopping-a-run.md).

## Language models

All calls go through `llm/client.py`, which speaks the OpenAI API and can therefore use Groq, OpenAI,
vLLM, Ollama and others. It asks for a JSON schema where the provider can enforce one, retries within
the deadline, and moves to the fallback models when a model is rate limited, retired or silent.

Text from documents, answers and visitors enters a prompt only through `agents/_prompting.py`. It is
placed between tags that the text can't close, with the note that it is data and not an instruction.

The evaluator is another model than the generator by default, because a model tends to overlook its own
mistakes.

## Observability

- `GET /metrics` exposes Prometheus metrics: requests, pipeline stages, model calls and tokens, agent and
  tool outcomes, cache lookups and jobs.
- Each answer reports its token usage and the time of each stage.
- Each response has an `X-Request-ID`, which is also in the logs. Logs can be written as JSON.
- OpenTelemetry tracing is available through the `otel` extra and is off by default.

See [ADR 0010](decisions/0010-observability.md).

## Web UI

`web/` is a Next.js application exported as static files, so it has no server and no secrets. It is one
workspace with three panels: conversations and documents, the thread with one input, and the sources and
checks of an answer. It reads the event streams of the API with `fetch`.

`NEXT_PUBLIC_API_BASE_URL` is set when the site is built.

## Extending SCRAG

| To replace | Implement | Wire it in |
| --- | --- | --- |
| The embedding backend | `Embedder` in `embeddings.py` | `create_embedder` in the same file |
| The vector store | `VectorStore` in `vectorstore/base.py` | `create_vector_store` in `vectorstore/` |
| The model client | `ChatClient` in `llm/client.py` | `build_container` in `container.py` |
| A tool of the agent | `Tool` in `orchestration/tools.py` | The tool registry in `container.py` |

The pipeline and the agent don't change.

## Scaling

- **Passages.** The NumPy store compares a query with every vector, which is comfortable up to some
  hundred thousand passages. `SCRAG_VECTOR_BACKEND=faiss` is the option beyond that.
- **Requests.** One process served about 50 requests a second at low latency on a laptop
  ([load testing](load-testing.md)). The API keeps no conversation in memory, so several instances can
  run behind a load balancer.
- **Limits.** Rate limits are counted per process. With several instances they need a shared store.
- **Model calls.** The guardrail scores all passages in one call, so the number of calls doesn't grow
  with `top_k`.

## Project layout

```text
src/scrag/
  api/             FastAPI application: routes, sessions, streaming, middleware, errors
  agents/          guardrail, generator, evaluator, follow-up rewriter, prompt helpers
  orchestration/   the bounded agent and its tools
  llm/             client for OpenAI-compatible providers
  vectorstore/     NumPy and FAISS stores, atomic persistence
  persistence/     Postgres: sessions, uploads, history, jobs, counters, SQL migrations
  observability/   Prometheus metrics, OpenTelemetry tracing
  pipeline.py      the self-correcting pipeline
  retriever.py     dense and hybrid search        sparse.py      BM25 and rank fusion
  reranker.py      optional cross-encoder         embeddings.py  local embedding backends
  loaders.py       text extraction                chunking.py    chunks within the limits
  ingest.py        load, chunk, embed, store      container.py   composition root
  config.py        all settings                   errors.py      errors and their HTTP status
  run_control.py   deadline and cancellation      usage.py       token accounting
  demo.py          limits and answer cache        auth.py        JWT for administrators
  evaluation*.py   metrics and comparisons        cli.py         command line tool
web/               Next.js web UI (static export)
scripts/           quality gate, smoke test, recording of samples, benchmarks
loadtests/         Locust profiles and a stand-in for the model provider
tests/             pytest suite, offline
data/docs/         sample documents               data/demo/     recorded sample answers
data/eval/         golden questions and reports of the published measurements
docs/              this documentation
```
