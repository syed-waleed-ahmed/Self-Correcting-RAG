# Self-Correcting RAG

Answers questions about your documents, checks every claim of the answer against
the passages it came from, and corrects itself: it searches again when something
is missing, and says so when the documents don't have the answer. A REST API, a
CLI and a web UI.

[![CI](https://github.com/syed-waleed-ahmed/Self-Correcting-RAG/actions/workflows/ci.yml/badge.svg)](https://github.com/syed-waleed-ahmed/Self-Correcting-RAG/actions/workflows/ci.yml)
[![Coverage](https://codecov.io/gh/syed-waleed-ahmed/Self-Correcting-RAG/graph/badge.svg)](https://codecov.io/gh/syed-waleed-ahmed/Self-Correcting-RAG)
[![CodeQL](https://github.com/syed-waleed-ahmed/Self-Correcting-RAG/actions/workflows/codeql.yml/badge.svg)](https://github.com/syed-waleed-ahmed/Self-Correcting-RAG/actions/workflows/codeql.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
[![Ruff](https://img.shields.io/badge/lint-ruff-261230)](https://github.com/astral-sh/ruff)

[Live demo](https://scrag-web.onrender.com) |
[API docs](https://scrag-api.onrender.com/docs) |
[Documentation](docs/) |
[Changelog](CHANGELOG.md) |
[Contributing](CONTRIBUTING.md)

![The SCRAG workspace: conversations and documents on the left, an answer with
numbered citations and the line "5 of 5 claims supported" in the middle, and the
cited passage highlighted in its document on the right](docs/images/live-demo.jpg)

*One of the demo's recorded answers. Each number opens the passage behind the
statement. The Checks tab lists every claim, what was searched, which passages were
left out and what changed between drafts.*

## Contents

- [Live demo](#live-demo)
- [Why this exists](#why-this-exists)
- [Architecture](#architecture)
- [Features](#features)
- [Install](#install)
- [Quickstart](#quickstart)
- [API reference](#api-reference)
- [Configuration](#configuration)
- [Project structure](#project-structure)
- [Development](#development)
- [Scaling notes](#scaling-notes)
- [Contributing](#contributing)
- [Security](#security)
- [License](#license)

## Live demo

- **Web UI:** https://scrag-web.onrender.com (mirror:
  https://syed-waleed-ahmed.github.io/Self-Correcting-RAG/)
- **API:** https://scrag-api.onrender.com, with interactive docs at
  [`/docs`](https://scrag-api.onrender.com/docs)

Everything runs on free tiers (Render, Neon Postgres, Groq). The API sleeps
after 15 idle minutes, so the first request can take about a minute. Uploads and
history are deleted after 24 hours; please don't upload personal data.

[![Play the demo video of Self-Correcting RAG](docs/images/demo-video.jpg)](https://www.syedwaleedahmed.me/work/self-correcting-rag/#demo)

*The demo as a [silent video of 30 seconds](https://www.syedwaleedahmed.me/work/self-correcting-rag/#demo):
one question about four things, three more searches for the one that is missing, and an answer
with its sources and all 5 claims supported.*

## Why this exists

Naive RAG retrieves some chunks, stuffs them into a prompt, and hopes the answer
is grounded. When an answer is wrong, the usual reason is a passage that was not
found, and no amount of rewriting repairs that. So this project corrects the
evidence first and the wording second:

- A guardrail agent scores every retrieved chunk, drops off-topic ones, and says
  whether the rest is enough to answer the question. If not, the pipeline
  searches once more, with up to three queries for what is missing.
- The answer cites its passages. An evaluator agent, another model than the one
  that wrote the answer, lists each claim with the passages that support it; the
  score is the share of supported claims.
- Unsupported claims go back to the generator, something missing goes back to the
  search, and the best attempt is returned.
- If the documents don't cover the question, the answer says exactly that.

## Architecture

```mermaid
flowchart TB
  query([query]) --> retriever["Retriever (vector store)<br/>hybrid: BM25 keywords + local embeddings,<br/>fused with Reciprocal Rank Fusion, top-k"]
  retriever --> guardrail["Guardrail agent (one call)<br/>drops off-topic chunks;<br/>is the rest enough?"]
  guardrail -->|"no: search once more<br/>with other words"| retriever
  guardrail -->|"nothing relevant"| abstain(["the documents don't cover this"])
  guardrail -->|yes| generator
  subgraph loop["Self-correction loop"]
    generator["Generator<br/>cites passages as [1]"] --> evaluator["Evaluator (another model)<br/>checks each claim"]
    evaluator -->|"unsupported claim"| generator
  end
  evaluator -->|"something is missing"| retriever
  evaluator -->|"best attempt"| answer([answer + claims + citations + score])
```

Each stage is a small, independently testable component wired together by a
composition root (`scrag/container.py`), so backends and models are swappable
without touching orchestration logic.

## Features

**Answers that check themselves**

- Four small agents: retriever, guardrail, generator and evaluator.
- Self-correction with new evidence: a second search when the passages or the
  answer lack something, and a bounded generate/evaluate loop that feeds the
  evaluator's critique back to the generator. It never returns a worse answer than
  one it already produced, and every attempt and search is returned for inspection
  ([ADR 0013](docs/decisions/0013-corrective-retrieval.md)). On 40 public questions of which
  most need several passages (MultiHop-RAG), the pipeline with the second search gets 31
  right, without it 23, and one plain generation 25
  ([results and their limits](docs/evaluation.md#a-second-search-answers-more-of-the-hard-questions-2027-01-01)).
- Honest scoring: the score is counted from the claims, not given by a model. An
  outage of the evaluator is reported as `unavailable`, never as a fabricated low
  score, and a question that the documents don't cover as `abstained`
  ([ADR 0014](docs/decisions/0014-claim-level-evaluation.md)).
- An evaluator that is tested itself: on answers in which people marked what is
  wrong (RAGTruth), it found 11 of 12 wrong ones and doubted 2 of 11 good ones. That
  is a first part of the benchmark; the free quota needs several days for all of it.
- Follow-up questions ("And for students?") are understood from the conversation.
- Provider-agnostic LLM: any OpenAI-compatible endpoint (Groq by default, or
  OpenAI / vLLM / Ollama) via config, with JSON schemas where the provider can
  enforce them, retries, fallback models, and one time limit for the whole run.

**Search and documents**

- Hybrid retrieval: BM25 + dense vectors fused with Reciprocal Rank Fusion.
  On a 60-question golden set at k=5 it finds as much as dense search alone
  (recall 0.992, a relevant document for every question). On harder public
  questions it finds clearly more of the evidence: 0.946 against 0.876 on SQuAD
  2.0, and 0.399 against 0.287 on MultiHop-RAG, where most questions need several
  passages. See [docs/evaluation.md](docs/evaluation.md).
- Keyword search works in every script. Text without spaces between words (Chinese,
  Japanese, Thai) is matched by pairs of characters; in uploaded documents, where
  Postgres does this search, only by a whole phrase between punctuation marks.
- Formats: TXT, Markdown, HTML, CSV (separated by commas, semicolons, tabs or
  `|`), JSON, DOCX, and PDF with the `docs` extra, with size and page limits;
  uploads are content-sniffed and zip-bomb checked.
- Overlapping chunks that are contiguous pieces of the document, end at sentences or
  table rows, and fit into what the embedding model reads. It ignores what goes beyond
  256 tokens: of chunks that are cut by characters only, it would never read 27% of a
  German test text and 66% of an Urdu one.
- Batched embedding, incremental upserts (`reset=false` skips unchanged documents and
  replaces changed ones), and atomic index publication that concurrent queries and
  other worker processes pick up safely.
- Pluggable vector store: dependency-free NumPy backend by default (exact cosine,
  `argpartition` top-k), optional FAISS backend for large corpora.

**Agent with tools** (`POST /agent/run`, `scrag agent`)

- A planner chooses tools from a typed, permissioned registry: document search, a
  safe calculator, read-only SQL over a catalog of the corpus, an optional SSRF-safe
  web fetch (allow-listed hosts only), and an approval-gated re-index.
- Tools run in parallel with timeouts and audit records.
- A writer answers from delimited, untrusted evidence with citations; the evaluator
  verifies the answer and can trigger one correction.
- Hard limits on steps, LLM calls and time, with token usage reported per run.

![An agent run in the web UI: the answer cites two results, and the Checks tab
lists two supported claims, the two SQL queries of the plan, the steps with
their times, and 1,730 tokens](docs/images/agent-run.jpg)

*A real run on 2026-12-28 with the demo's models. Asked which sample document has
the most passages and how many there are in total, the agent planned two
read-only SQL queries, ran them in parallel and cited both results: 3 LLM calls,
1,730 tokens.*

**Web UI** (`web/`, static export): a workspace with three panels

- **Conversations and documents:** search, rename, and delete with undo; private
  uploads by drag and drop, each with its own status; "Delete all my data".
- **Questions and answers:** one input for a checked answer, a search without a
  language model, or an agent run, over the sample documents, your uploads or
  both. The steps appear as they happen, and Stop ends a run before its next LLM
  call. Unsupported claims are marked in the text, and a question that the
  documents don't cover gets that as its answer.
- **Sources and checks:** each cited passage, highlighted in its whole document;
  every claim with its passages, the searches, a comparison of the drafts, the
  time and the tokens.

**Sessions, uploads and history** (optional Postgres + pgvector,
[ADR 0008](docs/decisions/0008-postgres-persistence-design.md))

- Anonymous sessions with hashed tokens and a fixed TTL; deleting a session (or its
  expiry) deletes everything in it.
- Document uploads ingested by a durable job queue (`SKIP LOCKED` leases, retries,
  resume after a restart).
- Search over your uploads, the sample corpus, or both (`scope`), with pgvector +
  Postgres full text fused by RRF.
- Conversation history and a daily demo budget that survive restarts.
- Tenant isolation tested end to end; the API still answers sample questions while
  the database is down.

**Running it**

- REST API (FastAPI) and CLI (Typer) over the same core, with a Dockerfile and
  docker-compose.
- Public demo mode: per-client rate limits and a flood guard, each visitor's
  daily share of a global budget of live LLM queries, recorded sample answers
  (labelled as cached), and a retrieval-only `/search` endpoint.
- Observability: Prometheus `/metrics` covers request and stage latency, LLM calls and
  tokens per model, and agent, tool, cache and job outcomes; every answer reports its
  real token usage and per-stage timings; optional OpenTelemetry tracing (console or
  OTLP) is off by default.
- Typed configuration (pydantic-settings), structured logging (optional JSON) with
  per-request IDs, robust output parsing (decimals, percentages, fractions), and a
  sanitized error contract that never leaks internals.

**Measured and tested**

- `scrag eval` reports recall@k, hit rate, MRR and nDCG on a 60-question golden
  dataset; `scrag eval --compare N` compares answers across a dense baseline, hybrid
  search, the self-correcting pipeline and the agent, paced to provider limits.
- Scripts for public data: harder questions (SQuAD 2.0, MultiHop-RAG), the test of
  the evaluator (RAGTruth), and faults planted on purpose.
- Load tests (`loadtests/`, Locust with an LLM stand-in) with recorded results,
  run in CI against the real image at the free plan's CPU and memory
  ([docs/load-testing.md](docs/load-testing.md)).
- Tests run with fakes (no network, no torch), in CI across Python 3.10-3.12,
  plus a job against a real Postgres with pgvector, and lint, format and type
  checks.

## Install

```bash
# 1. Clone and create a virtual environment
git clone https://github.com/syed-waleed-ahmed/Self-Correcting-RAG.git
cd Self-Correcting-RAG
python -m venv .venv
source .venv/bin/activate            # Windows (PowerShell): .venv\Scripts\Activate.ps1

# 2. Install with the lightweight ONNX embedder (no torch) and PDF support
pip install -e ".[onnx,docs]"        # add ,dev for tests + lint: ".[onnx,docs,dev]"

# 3. Configure your key
cp .env.example .env                 # Windows: copy .env.example .env
#     then edit .env and set GROQ_API_KEY
```

Optional extras: `.[local]` (torch-based embedder; same vectors, about twice the
memory), `.[faiss]` (FAISS backend), `.[postgres]` (sessions, uploads, history),
`.[auth]` (JWT admin auth), `.[dev]` (tests + lint), `.[all]`.

> Get a free Groq API key at https://console.groq.com. Any OpenAI-compatible
> endpoint works - set `SCRAG_LLM_BASE_URL` and the model names accordingly.

## Quickstart

### CLI

```bash
scrag ingest                                   # build the index from data/docs
scrag query "What triggers self-correction?"   # ask a question
scrag eval --k 5                               # retrieval metrics: dense vs hybrid
scrag info                                     # show config + index status
```

### REST API

```bash
scrag serve                                    # http://localhost:8000 (docs at /docs)
```

```bash
# Build the index, then ask a question.
curl -X POST localhost:8000/ingest -H 'content-type: application/json' -d '{"reset": true}'

curl -X POST localhost:8000/query -H 'content-type: application/json' \
     -d '{"query": "What does the BM25 parameter k1 control?"}'
```

Example `/query` response:

```json
{
  "query": "What does the BM25 parameter k1 control?",
  "answer": "The BM25 parameter k1 controls term-frequency saturation, meaning that after a term has appeared a few times, additional occurrences add less and less to the score [1].",
  "evaluation_status": "passed",
  "evaluation_score": 1.0,
  "evaluation_explanation": "The answer's one claim is supported by the documents.",
  "attempts": 1,
  "best_attempt": 1,
  "attempt_history": [
    { "number": 1, "score": 1.0, "citations": [1], "missing": "", "judge_model": "openai/gpt-oss-120b",
      "claims": [{ "text": "k1 controls term-frequency saturation, ...", "supported": true, "documents": [1] }] }
  ],
  "searches": [
    { "query": "What does the BM25 parameter k1 control?", "reason": "question", "found": 5, "kept": 2 }
  ],
  "used_chunks": [
    { "source": "bm25-keyword-search.md", "text": "# BM25 keyword search...", "score": 0.48, "guardrail_score": 1.0 }
  ],
  "rejected_chunks": [
    { "source": "hybrid-search-rrf.md", "text": "# Hybrid search with...", "score": 0.22, "guardrail_score": 0.1 }
  ],
  "timings_ms": { "retrieve": 6.8, "guardrail": 881.3, "generate": 277.2, "evaluate": 525.0, "total": 1690.8 }
}
```

- `attempts` is the number of generate/evaluate attempts executed; `best_attempt`
  is the one whose answer was returned.
- `evaluation_status` is `passed` (every claim is supported, or as many as
  `SCRAG_EVAL_THRESHOLD` asks for), `below_threshold`, `abstained` (the answer says
  that the documents don't cover the question), `unavailable` (the evaluator
  failed) or `skipped` (nothing was retrieved). The last three have no
  `evaluation_score`. `passed` means that an LLM judge found a passage for each
  claim; it is a heuristic signal, not verification.
- `[1]` in an answer is the first entry of `used_chunks`, in every attempt.
- `searches` lists each search with its reason, and `rejected_chunks` what the
  guardrail dropped. `guardrail_score` is `null` when a chunk could not be scored
  (the guardrail fails open and keeps it; `guardrail_failed` is then `true`).

### Docker

```bash
export GROQ_API_KEY=your_key_here
docker compose up --build                      # API on http://localhost:8000
```

## API reference

Auth is enforced only when `SCRAG_API_AUTH_TOKEN` (or JWT admins) is set (see
[Security](#security)). "yes" means that the route needs the operator's
credential unless demo mode opens it to visitors; "operator", that the demo needs
it too. All routes are served under `/api/v1`; those in this first table also work
without the prefix.

| Method | Path      | Auth | Description                                       |
| ------ | --------- | :--: | ------------------------------------------------- |
| GET    | `/health` |  no  | Liveness, index size, model + backend info        |
| GET    | `/metrics` | operator | Prometheus metrics                              |
| GET    | `/demo`   |  no  | Sample questions, demo limits, today's budget     |
| POST   | `/search` | yes  | Retrieval only (no LLM): ranked chunks with scores |
| POST   | `/query`  | yes  | Run the full self-correcting pipeline for a query |
| POST   | `/agent/run` | yes | Bounded agent: plan, tools, write, verify       |
| POST   | `/query/stream`, `/agent/run/stream` | yes | The same, streamed as Server-Sent Events; closing the stream stops the run |
| GET    | `/samples`, `/samples/{name}` | yes | The indexed documents and the text of one |
| GET    | `/agent/tools` | yes | Tool catalog with permissions and input schemas |
| POST   | `/ingest` | operator | (Re)build the index from the configured docs dir |
| GET    | `/docs`   |  no  | Interactive OpenAPI (Swagger) UI                  |

With a database configured (`SCRAG_DATABASE_URL`), these session routes exist
under `/api/v1`. Send the session's token as `X-Session-Token`. Their auth is
"yes": on a private server they also need the operator's credential, as
`Authorization: Bearer ...` or `X-API-Key: ...` next to it.

| Method | Path | Description |
| ------ | ---- | ----------- |
| POST   | `/sessions` | Start an anonymous session; returns the token once |
| GET / DELETE | `/sessions/me` | Usage and limits / delete the session and all its data now |
| POST   | `/documents` | Upload a file (multipart `file`); `202` with an ingestion job |
| GET    | `/documents`, `/documents/{id}` | Your documents and their status |
| GET    | `/documents/{id}/content` | The text of a document, for showing a cited passage in place |
| DELETE | `/documents/{id}` | Delete a document and its chunks |
| GET    | `/jobs/{id}` | Ingestion job status |
| GET / PATCH / DELETE | `/conversations`, `/conversations/{id}` | Saved history; `PATCH {"title": "..."}` renames |
| GET    | `/admin/stats` | Row counts (operator only) |

The `/stream` variants send `event: progress` once per stage (pipeline) or per
trace event (agent). They end with `event: result`, which carries the same body
as the plain endpoint, or with `event: error`, which uses the usual error shape
plus `status`. Validation, rate-limit and session checks still fail as ordinary
HTTP errors before the stream starts.

`POST /query`, `POST /search` and `POST /agent/run` take `scope`: `samples` (default), `session`
(your uploads) or `all` (both, fused). With a session, `/query` and `/agent/run` save the
turn and return `conversation_id`; pass it back to continue the conversation. Without one,
send the last turns as `history` (up to three `{"question", "answer"}`). A follow-up is
rewritten into a question of its own, returned as `standalone_question`.

`POST /ingest` takes `{"reset": true}` (default) to rebuild the index from the
docs directory, or `{"reset": false}` to upsert: unchanged documents are skipped,
changed ones re-embedded, new ones added, and nothing is deleted. The index records
its embedding model: after changing `SCRAG_EMBEDDING_MODEL`, rebuild it. The response
reports `added_documents`, `updated_documents` and `skipped_documents`. One
ingestion runs at a time per process; a concurrent request gets `409`.

Errors (other than `422` request validation) share one shape, and every
response carries an `X-Request-ID` header that matches the server logs:

```json
{ "error": "llm_error", "detail": "The language model provider request failed. Please retry.", "request_id": "3f9c..." }
```

| Status | `error` codes                                                                    |
| ------ | -------------------------------------------------------------------------------- |
| 400    | `invalid_query`, `query_too_long`                                                |
| 401    | `unauthorized`, `session_required`                                               |
| 403    | `forbidden`                                                                      |
| 404    | `not_found` (also for another session's resources)                               |
| 409    | `index_empty`, `ingest_in_progress`, `documents_not_found`, `no_documents`, `session_quota_exceeded` |
| 411 / 413 / 415 / 422 | `length_required`, `upload_too_large` / `payload_too_large` / `document_too_long`, `unsupported_file_type`, `unreadable_document` |
| 429    | `rate_limited`, `demo_budget_exhausted`, `client_quota_exceeded` (your daily share of the demo budget), `client_session_quota_exceeded`, `client_upload_quota_exceeded` (sessions or uploads per day on the demo) |
| 500    | `internal_error`, `configuration_error`, `embedding_dimension_mismatch`, `embedding_error`, `index_incompatible` |
| 502    | `llm_error`, `llm_model_unavailable` (the provider no longer serves the model), `llm_empty_reply` |
| 503    | `llm_not_configured`, `llm_rate_limited`, `persistence_disabled`, `database_unavailable`, `storage_full`, `session_capacity` (too many active sessions) |
| 504    | `run_timeout` (the run took longer than `SCRAG_QUERY_TIMEOUT_S`)                  |

## Configuration

All settings are environment-driven (prefix `SCRAG_`), with a `.env` fallback.
The API key also accepts the conventional `GROQ_API_KEY` / `OPENAI_API_KEY`.
[`.env.example`](.env.example) holds the common settings;
[`src/scrag/config.py`](src/scrag/config.py) has the full list.

> The default models were verified on Groq's free tier on 2026-12-29. Providers
> change their model lists often; if a model ID starts failing, check
> https://console.groq.com/docs/models.

Highlights:

| Variable                       | Default                          | Meaning                                 |
| ------------------------------ | -------------------------------- | --------------------------------------- |
| `GROQ_API_KEY`                 | (none)                           | LLM API key (required for `/query`)     |
| `SCRAG_LLM_BASE_URL`           | `https://api.groq.com/openai/v1` | OpenAI-compatible endpoint              |
| `SCRAG_GENERATOR_MODEL`        | `qwen/qwen3.8-27b`               | Writes the answers (also `SCRAG_GUARDRAIL_MODEL`, `SCRAG_REWRITER_MODEL`) |
| `SCRAG_EVALUATOR_MODEL`        | `openai/gpt-oss-120b`            | Checks the answers; better not the generator's model |
| `SCRAG_GENERATOR_MAX_TOKENS`   | `800`                            | Longest answer (`SCRAG_EVALUATOR_MAX_TOKENS`: longest verdict, `2048`) |
| `SCRAG_QUERY_TIMEOUT_S`        | `60`                             | Seconds for a whole `/query`, retries and fallbacks included |
| `SCRAG_VECTOR_BACKEND`         | `numpy`                          | `numpy` or `faiss`                      |
| `SCRAG_TOP_K`                  | `5`                              | Chunks retrieved per query              |
| `SCRAG_RETRIEVAL_MODE`         | `hybrid`                         | `hybrid` (BM25 + dense, RRF) or `dense` |
| `SCRAG_EMBEDDING_BACKEND`      | `auto`                           | `fastembed`, `sentence-transformers` or `auto` |
| `SCRAG_GUARDRAIL_MODE`         | `batch`                          | `batch` (one call) or `per_chunk`       |
| `SCRAG_DEMO_MODE`              | `false`                          | Rate limits, daily budget, query caps, operator-only ingest |
| `SCRAG_DEMO_DAILY_QUERY_BUDGET`| `30`                             | Live pipeline runs per UTC day (demo)   |
| `SCRAG_DEMO_CLIENT_DAILY_RUNS` | `10`                             | Each client's share of that budget (demo) |
| `SCRAG_DEMO_CLIENT_DAILY_SESSIONS` | `10`                         | Sessions each client may start per UTC day (demo) |
| `SCRAG_DEMO_CLIENT_DAILY_UPLOADS` | `20`                          | Documents each client may upload per UTC day (demo) |
| `SCRAG_LLM_FALLBACK_MODELS`    | `[]`                             | Models to try when the main one is rate limited, retired or silent |
| `SCRAG_GUARDRAIL_THRESHOLD`    | `0.3`                            | Min relevance to keep a chunk           |
| `SCRAG_GUARDRAIL_MAX_TOKENS`   | `8`                              | Reply budget in `per_chunk` mode (use 256 for reasoning models such as `openai/gpt-oss-20b`) |
| `SCRAG_EVAL_THRESHOLD`         | `1.0`                            | Share of supported claims from which an answer is `passed` |
| `SCRAG_MAX_SELF_CORRECT_STEPS` | `2`                              | Max generate/evaluate attempts (1-10)   |
| `SCRAG_MAX_CORRECTIVE_SEARCHES`| `1`                              | Extra rounds of search when passages or answer lack something (0 = never) |
| `SCRAG_RERANK_MODEL`           | (unset)                          | Cross-encoder that reorders `SCRAG_RERANK_CANDIDATES` (`20`) chunks per search; [helps single facts, hurts questions over several passages](docs/evaluation.md) |
| `SCRAG_API_AUTH_TOKEN`         | (unset)                          | If set, every route except `/health`, `/demo` and the API docs requires it; in demo mode only `/ingest`, `/metrics` and `/admin/stats` do |
| `SCRAG_MAX_REQUEST_BYTES`      | `65536`                          | Largest request body outside uploads    |
| `SCRAG_HTTP_TOOL_ALLOWED_HOSTS`| `[]`                             | Hosts the agent's `web_fetch` may GET over HTTPS (empty = tool off) |
| `SCRAG_DATABASE_URL`           | (unset)                          | Postgres + pgvector for sessions, uploads, history (also `DATABASE_URL`) |
| `SCRAG_SESSION_TTL_HOURS`      | `24`                             | Sessions and their data are deleted after this |
| `SCRAG_SESSION_MAX_DOCUMENTS`  | `5`                              | Uploads per session (`SCRAG_UPLOAD_MAX_BYTES` caps each, default 1 MB) |
| `SCRAG_ADMIN_SUBJECTS`         | `[]`                             | JWT `sub`s with operator rights (with `SCRAG_AUTH_JWKS_URL` or `SCRAG_AUTH_JWT_SECRET`) |
| `SCRAG_OTEL_EXPORTER`          | `none`                           | Tracing: `none`, `console` or `otlp` (needs the `otel` extra) |
| `SCRAG_LLM_PRICES`             | `{}`                             | List prices per model (USD per million tokens) for cost estimates |

## Project structure

```text
src/scrag/
  config.py            typed settings (pydantic-settings)
  models.py            pydantic domain + API schemas
  chunking.py          overlapping chunks within character and token limits
  loaders.py           text extraction: txt/md/html/csv/json/pdf/docx
  embeddings.py        Embedder protocol + FastEmbedEmbedder (ONNX, preferred by
                       `auto`) and lazy sentence-transformers backends
  vectorstore/         VectorStore ABC, numpy (default), faiss (optional),
                       atomic generation-based persistence
  llm/                 provider-agnostic OpenAI-compatible ChatClient
  agents/              guardrail, generator, evaluator, follow-up rewriter
                       (+ shared prompting, parsing, citation checks)
  errors.py            domain errors -> HTTP status + client-safe message
  logging_config.py    structured logging (optional JSON) with request IDs
  retriever.py         dense and hybrid (BM25 + dense, RRF) retrievers
  reranker.py          optional cross-encoder on top of a retriever
  sparse.py            in-process BM25 index + Reciprocal Rank Fusion
  evaluation.py        golden-set retrieval/answer metrics (`scrag eval`)
  demo.py              rate limiter, daily budget, answer cache
  observability/       Prometheus metrics + optional OpenTelemetry tracing
  evaluation_compare.py  answer-quality comparison across configurations
  persistence/         Postgres: sessions, uploads, history, job queue,
                       persistent budget, SQL migrations (up + down)
  auth.py              bearer-JWT verification for admins
  orchestration/       tool registry + bounded agent workflow
  usage.py             per-run LLM token accounting
  run_control.py       time limit and cancellation of a run
  ingest.py            load -> chunk -> embed -> index
  pipeline.py          self-correcting orchestrator (searches again, keeps best attempt)
  container.py         composition root / dependency wiring
  api/                 FastAPI app factory, middleware, error contract, routes,
                       session routes, deps
  cli.py               Typer CLI (ingest / query / serve / info / agent / eval / db)
scripts/verify.py      single command for every CI quality gate
scripts/smoke.py       smoke test for a running API (local or deployed)
scripts/record_samples.py  record real runs for the demo's sample questions
scripts/paired_bootstrap.py  confidence intervals for hybrid vs dense retrieval
scripts/hard_questions.py  search and answers on SQuAD 2.0 and MultiHop-RAG
scripts/answer_scoring.py  how an answer to those questions is graded
scripts/judge_benchmark.py  does the evaluator find what people marked as wrong?
scripts/fault_injection.py  does the pipeline notice planted faults?
scripts/eval_data.py, eval_common.py, earlier_release.py
                       shared by the scripts above: datasets, quota, release 0.7.7
loadtests/             Locust profiles, an LLM stand-in and a results summarizer
web/                   Next.js + Tailwind UI (static export): the workspace and an about page
data/docs/             the sample documents that `scrag ingest` indexes
data/eval/             golden dataset for `scrag eval`
data/demo/             recorded sample answers served by the demo
docs/                  evaluation, deployment, threat model, load testing,
                       decisions (ADRs), risks and free-tier limits (planning/)
tests/                 pytest suite (fakes; no network or torch)
```

## Development

```bash
pip install -e ".[onnx,docs,dev]"
pre-commit install              # ruff, format, secret and whitespace checks on every commit
python scripts/verify.py        # lint + format check + mypy + tests (what CI runs)
python scripts/verify.py --fix  # apply ruff fixes/formatting first
```

CI also runs CodeQL and a dependency audit (`pip-audit` on what the Docker
image ships, `npm audit` on the web UI). Load tests (no API key needed; an LLM
stand-in replaces the provider) are described in
[docs/load-testing.md](docs/load-testing.md):

```bash
pip install -e ".[load]"
python loadtests/mock_llm.py &   # OpenAI-compatible stand-in on :8090
SCRAG_LLM_API_KEY=mock SCRAG_LLM_BASE_URL=http://127.0.0.1:8090/v1 scrag serve &
locust -f loadtests/locustfile.py --headless -u 20 -r 5 -t 2m --host http://127.0.0.1:8000 Visitor
```

The tests run in seconds with no network or API key. Two groups skip
unless their dependency is present, and CI runs both:
- the FAISS tests need `faiss-cpu`;
- the Postgres tests need `TEST_DATABASE_URL` pointing at a disposable
  Postgres with pgvector, e.g.
  `docker run -e POSTGRES_PASSWORD=pg -p 5432:5432 pgvector/pgvector:pg17` and
  `TEST_DATABASE_URL=postgresql://postgres:pg@localhost:5432/postgres`.

The test suite injects a fake embedder and a scriptable fake LLM client, so it
runs with no API key, no network, and no torch - the same path CI uses on Python
3.10, 3.11 and 3.12. See [CONTRIBUTING.md](CONTRIBUTING.md) for the full workflow
and [CHANGELOG.md](CHANGELOG.md) for release notes.

## Scaling notes

- The NumPy backend does exact brute-force cosine search with O(n) top-k
  selection - comfortable into the hundreds-of-thousands-of-chunks range. Beyond
  that, switch `SCRAG_VECTOR_BACKEND=faiss` (swap `IndexFlatIP` for IVF/HNSW for
  approximate search at very large scale - the persistence contract is unchanged).
- Guardrail scoring is one batched LLM call per query by default
  (`SCRAG_GUARDRAIL_MODE=batch`), so the number of requests doesn't grow with
  `top_k`. In `per_chunk` mode, or when a batched reply can't be parsed, the
  per-chunk calls are fanned out across a thread pool
  (`SCRAG_GUARDRAIL_MAX_WORKERS`).
- The LLM layer is stateless and provider-agnostic, so the API scales
  horizontally behind a load balancer; the vector index is loaded per worker or
  externalized via FAISS.

## Contributing

Contributions are welcome: bug reports, documentation fixes, new retrieval or
embedding backends, evaluation data, and UI work.
- Start with [CONTRIBUTING.md](CONTRIBUTING.md): setup, the checks CI runs, and
  conventions.
- Read the architecture decisions in [docs/decisions/](docs/decisions/).
- Taking part means following the [code of conduct](CODE_OF_CONDUCT.md).
- Report security issues privately ([SECURITY.md](SECURITY.md)).

To run your own copy of the demo, follow
[docs/deployment.md](docs/deployment.md#deploy-your-own-copy). It takes a
fork, a free Render account and a free Groq key. What runs on its own after
that, and what needs a maintainer, is in
[Leaving it unattended](docs/deployment.md#leaving-it-unattended).

## Security

- Secrets are read from the environment / `.env` only - never hard-coded and
  never logged. `.env` is git-ignored; commit `.env.example` instead.
- Optional API auth: set `SCRAG_API_AUTH_TOKEN` to require a shared secret
  (`Authorization: Bearer ...` or `X-API-Key: ...`), compared in constant time.
  - Outside demo mode the server is then private: every route needs it, sessions
    and uploads included. Only `/health` (for probes), `/demo` (features and
    sample questions) and the API docs stay open. A test checks every route.
  - In demo mode, visitors may search, ask, run the agent and use sessions
    (behind the rate limits and budgets); `/ingest`, `/metrics` and
    `/admin/stats` still need it.
  - The web UI has no login and can't send it, so it doesn't work with a private
    server; use the API.
- Found a vulnerability? Report it privately, as described in
  [SECURITY.md](SECURITY.md), not in a public issue. The
  [threat model](docs/threat-model.md) lists every control and its residual
  risk; [ADR 0011](docs/decisions/0011-security-hardening.md) explains the
  design.
- Restrict CORS in production via `SCRAG_CORS_ALLOW_ORIGINS` (defaults to all
  origins for easy local use).
- No arbitrary file access: ingestion only reads the server-configured
  `docs_dir`. Uploads are size-checked before the body is parsed, their bytes
  must match their extension, DOCX containers are checked for zip bombs before
  inflating, the text is measured while it is extracted, their names are reduced
  to a safe base name, and only extracted text is stored. Every other request
  body is capped too.
- Agent tools are read-only by construction:
  - SQL runs on a private in-memory catalog under an authorizer that allows
    only SELECT over two tables, with a time budget;
  - web fetching is off unless hosts are allow-listed, and never reaches
    private or internal addresses (checked after DNS and pinned for the
    connection, so DNS rebinding can't get around it).
- Layered quotas on the demo: a flood guard before routing, per-client rate
  limits, each visitor's daily share, a global daily budget, daily limits on
  each visitor's sessions and uploads, and caps on stored documents and live
  sessions.
- API responses carry `Cache-Control: no-store`, `nosniff`, a deny-all CSP and
  `X-Frame-Options: DENY`; secrets never appear in `repr(settings)` or logs.
- Questions, uploads and answers are sent to the configured LLM provider
  (Groq on the demo). The UI says so.
- With a database, each visitor's daily counts (live runs, sessions, uploads)
  are stored under a keyed hash (HMAC-SHA256) of their address, never the
  address itself, and deleted after a day. The UI says so.
- A daily GitHub Actions run (`live-check.yml`) smoke-tests the live demo; a
  failure emails the maintainer.
- Sessions: tokens are 256-bit random values stored only as SHA-256 hashes;
  every query is scoped by session, and other sessions' data answers 404.
- Optional JWT admin auth (e.g. Supabase Auth): algorithms come from the
  configuration, never from the token, and `exp`, `sub` and `aud` are required.
- The container image runs as a non-root user.
- The web UI is a static export with no secrets. The Render site sends a
  Content-Security-Policy that allows network calls only to the API, plus
  `X-Frame-Options: DENY`, `Referrer-Policy` and `Permissions-Policy`.
- Repository protections:
  - secret scanning with push protection, so a commit containing a credential
    is rejected;
  - CodeQL code scanning;
  - Dependabot alerts and security updates;
  - a CI dependency audit (`pip-audit`, `npm audit`);
  - `main` only changes through pull requests with passing CI.

## License

[MIT](LICENSE) (c) Syed Waleed Ahmed
