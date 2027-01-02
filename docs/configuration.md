# Configuration

SCRAG is configured through environment variables. A `.env` file in the working directory is read as well;
the environment wins over it. Start from [`.env.example`](../.env.example), which has the common settings.

Only the key of the model provider is required, and only for answers: search and indexing work without it.

- Lists and maps are written as JSON: `SCRAG_LLM_FALLBACK_MODELS=["model-a", "model-b"]`.
- "unset" means that the setting has no value and the feature is off or uses a built-in choice.
- The settings are defined and validated in [`src/scrag/config.py`](../src/scrag/config.py). A test compares
  this page with it, so every setting is listed here with its real default.

Sections:
[language model](#language-model) ·
[embeddings](#embeddings) ·
[documents and index](#documents-and-index) ·
[search and self-correction](#search-and-self-correction) ·
[agent](#agent) ·
[API server](#api-server) ·
[answer cache](#answer-cache) ·
[public demo](#public-demo) ·
[database](#database) ·
[administrators](#administrators) ·
[observability](#observability)

## Language model

| Variable | Default | Meaning |
| --- | --- | --- |
| `SCRAG_LLM_API_KEY` | unset | Key of the provider. `GROQ_API_KEY` and `OPENAI_API_KEY` are accepted too; the first one set in this order wins |
| `SCRAG_LLM_BASE_URL` | `https://api.groq.com/openai/v1` | Any OpenAI-compatible endpoint |
| `SCRAG_GENERATOR_MODEL` | `qwen/qwen3.8-27b` | Writes the answers, and plans and writes for the agent |
| `SCRAG_EVALUATOR_MODEL` | `openai/gpt-oss-120b` | Checks the answers. Choose another model than the generator |
| `SCRAG_GUARDRAIL_MODEL` | `qwen/qwen3.8-27b` | Grades the passages |
| `SCRAG_REWRITER_MODEL` | unset | Rewrites follow-up questions. Unset: the guardrail's model |
| `SCRAG_LLM_FALLBACK_MODELS` | `[]` | Tried in order when a model is rate limited, retired or returns nothing |
| `SCRAG_LLM_REASONING_EFFORT` | `{"openai/gpt-oss-120b": "low", "openai/gpt-oss-20b": "low"}` | Sent as `reasoning_effort` with calls to these models |
| `SCRAG_GENERATOR_MAX_TOKENS` | `800` | Longest answer. One that reaches it is marked as cut off |
| `SCRAG_EVALUATOR_MAX_TOKENS` | `2048` | Longest verdict. It repeats each claim, so it is longer than the answer |
| `SCRAG_LLM_TIMEOUT` | `30.0` | Seconds for one call |
| `SCRAG_LLM_MAX_RETRIES` | `3` | Retries of a failed call, within the deadline of the run |

The default models were checked on Groq's free tier on 2026-12-29. Providers retire models often: if a
model ID starts to fail, look at [Groq's list](https://console.groq.com/docs/models).

## Embeddings

| Variable | Default | Meaning |
| --- | --- | --- |
| `SCRAG_EMBEDDING_BACKEND` | `auto` | `fastembed` (ONNX), `sentence-transformers` (PyTorch), or `auto` for the first one installed. Both give the same vectors |
| `SCRAG_EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Rebuild the index after a change |
| `SCRAG_EMBEDDING_DIM` | `384` | Length of the model's vectors |
| `SCRAG_EMBEDDING_CACHE_DIR` | unset | Folder for the model files |
| `SCRAG_EMBEDDING_BATCH_SIZE` | `8` | Larger batches are not faster on a CPU, and their memory [is never released](load-testing.md#embedding-in-batches-of-eight) |
| `SCRAG_EMBEDDING_THREADS` | unset | ONNX Runtime threads. Unset: one per core. Use `1` where CPU time is limited, as the Docker image does |
| `SCRAG_WARM_UP_ON_START` | `true` | Load the model and the keyword index in the background at start |

## Documents and index

| Variable | Default | Meaning |
| --- | --- | --- |
| `SCRAG_DOCS_DIR` | `data/docs` | Folder that `scrag ingest` and `POST /ingest` read |
| `SCRAG_INDEX_DIR` | `data/index` | Folder of the saved index |
| `SCRAG_VECTOR_BACKEND` | `numpy` | `numpy`, or `faiss` with the `faiss` extra |
| `SCRAG_CHUNK_SIZE` | `1000` | Longest passage in characters. The embedding model's token limit applies as well |
| `SCRAG_CHUNK_OVERLAP` | `150` | Characters that neighbouring passages share |
| `SCRAG_MAX_DOCUMENT_BYTES` | `10000000` | Larger files are skipped |
| `SCRAG_MAX_PDF_PAGES` | `300` | Longest PDF. An upload may have 50 pages at most, even if this is higher |

## Search and self-correction

| Variable | Default | Meaning |
| --- | --- | --- |
| `SCRAG_RETRIEVAL_MODE` | `hybrid` | `hybrid` (BM25 and vectors) or `dense` (vectors only) |
| `SCRAG_TOP_K` | `5` | Passages retrieved for a question |
| `SCRAG_HYBRID_CANDIDATE_POOL` | `20` | Passages that each half of a hybrid search contributes |
| `SCRAG_RRF_K` | `60` | Constant of Reciprocal Rank Fusion |
| `SCRAG_RERANK_MODEL` | unset | Cross-encoder that reorders the candidates, for example `Xenova/ms-marco-MiniLM-L-6-v2`. [Helps questions about one fact, hurts those over several passages](evaluation.md#a-reranker-helps-one-kind-of-question-and-hurts-the-other) |
| `SCRAG_RERANK_CANDIDATES` | `20` | Passages that the cross-encoder sees |
| `SCRAG_GUARDRAIL_THRESHOLD` | `0.3` | Lowest relevance, from 0 to 1, to keep a passage |
| `SCRAG_GUARDRAIL_MODE` | `batch` | `batch` grades all passages in one call, `per_chunk` each in its own |
| `SCRAG_GUARDRAIL_MAX_WORKERS` | `4` | Parallel calls in `per_chunk` mode |
| `SCRAG_GUARDRAIL_MAX_TOKENS` | `8` | Length of a reply in `per_chunk` mode. Reasoning models need about `256` |
| `SCRAG_MAX_CORRECTIVE_SEARCHES` | `1` | Extra rounds of search when something is missing. `0` turns them off |
| `SCRAG_MAX_SELF_CORRECT_STEPS` | `2` | Most drafts of an answer |
| `SCRAG_EVAL_THRESHOLD` | `1.0` | Share of supported claims from which an answer is `passed` |
| `SCRAG_QUERY_TIMEOUT_S` | `60.0` | Seconds for a whole question, with retries and fallback models |

## Agent

| Variable | Default | Meaning |
| --- | --- | --- |
| `SCRAG_AGENT_MAX_STEPS` | `4` | Most tool calls in a plan |
| `SCRAG_AGENT_MAX_LLM_CALLS` | `6` | Most model calls of a run |
| `SCRAG_AGENT_TIMEOUT_S` | `90.0` | Seconds for a whole run |
| `SCRAG_AGENT_BUDGET_COST` | `2` | Live answers that a run costs on the demo |
| `SCRAG_SQL_TOOL_ENABLED` | `true` | Read-only SQL over a catalogue of the sample documents |
| `SCRAG_HTTP_TOOL_ALLOWED_HOSTS` | `[]` | Hosts that `web_fetch` may read, such as `docs.example.com` or `*.example.com`. Empty: the tool is off |
| `SCRAG_HTTP_TOOL_MAX_BYTES` | `200000` | Largest page |
| `SCRAG_HTTP_TOOL_TIMEOUT_S` | `8.0` | Seconds for a page |

## API server

| Variable | Default | Meaning |
| --- | --- | --- |
| `SCRAG_API_HOST` | `0.0.0.0` | Address to listen on |
| `SCRAG_API_PORT` | `8000` | Port to listen on |
| `SCRAG_API_AUTH_TOKEN` | unset | Makes the server private. In demo mode it protects only the operator's routes ([details](api.md#authentication)) |
| `SCRAG_CORS_ALLOW_ORIGINS` | `["*"]` | Origins that browsers may call from. Restrict it in production |
| `SCRAG_MAX_REQUEST_BYTES` | `65536` | Largest request body, uploads excepted |
| `SCRAG_FORWARDED_IP_HEADER` | unset | Behind a proxy: the header with the visitor's address |
| `SCRAG_FORWARDED_IP_HOPS` | `1` | Trusted proxies that add to that header. The address is counted from the right |
| `SCRAG_LOG_LEVEL` | `INFO` | Log level |
| `SCRAG_LOG_JSON` | `false` | Write logs as JSON |

## Answer cache

| Variable | Default | Meaning |
| --- | --- | --- |
| `SCRAG_ANSWER_CACHE_TTL_SECONDS` | `3600` | How long a checked answer is reused |
| `SCRAG_ANSWER_CACHE_SIZE` | `256` | Most answers kept |
| `SCRAG_SAMPLES_PATH` | `data/demo/samples.json` | Recorded answers to the sample questions |

## Public demo

These apply only with `SCRAG_DEMO_MODE=true`. "Visitor" means a client address, and a day starts at
midnight UTC.

| Variable | Default | Meaning |
| --- | --- | --- |
| `SCRAG_DEMO_MODE` | `false` | Limits and budgets for anonymous visitors; `/ingest` only for the operator |
| `SCRAG_DEMO_DAILY_QUERY_BUDGET` | `30` | Live answers a day, for all visitors together |
| `SCRAG_DEMO_CLIENT_DAILY_RUNS` | `10` | A visitor's share of them |
| `SCRAG_DEMO_CLIENT_DAILY_SESSIONS` | `10` | New sessions a day for each visitor |
| `SCRAG_DEMO_CLIENT_DAILY_UPLOADS` | `20` | Uploads a day for each visitor |
| `SCRAG_DEMO_RATE_LIMIT_PER_MINUTE` | `6.0` | Requests to the expensive routes for each visitor |
| `SCRAG_DEMO_RATE_LIMIT_BURST` | `3` | How many of them may come at once |
| `SCRAG_DEMO_FLOOD_LIMIT_PER_MINUTE` | `120.0` | All requests of a visitor, `/health` excepted |
| `SCRAG_DEMO_FLOOD_BURST` | `60` | How many of them may come at once |
| `SCRAG_DEMO_MAX_QUERY_CHARS` | `300` | Longest question |
| `SCRAG_DEMO_TOP_K` | `5` | Passages retrieved for a question |
| `SCRAG_CLIENT_KEY_SECRET` | unset | Key of the hash under which a visitor's counters are stored. Unset: derived from the operator's token |

## Database

| Variable | Default | Meaning |
| --- | --- | --- |
| `SCRAG_DATABASE_URL` | unset | Postgres with pgvector, for sessions, uploads and history. `DATABASE_URL` is accepted too |
| `SCRAG_DB_POOL_MAX` | `4` | Most connections |
| `SCRAG_DB_CONNECT_TIMEOUT_S` | `5.0` | Seconds to wait for a connection |
| `SCRAG_DB_RETRY_INTERVAL_S` | `30.0` | Pause after a failed connection, during which requests fail at once |
| `SCRAG_DB_MIGRATE_ON_START` | `true` | Apply migrations on first use. Otherwise run `scrag db upgrade` |
| `SCRAG_SESSION_TTL_HOURS` | `24.0` | Age at which a session and its data are deleted |
| `SCRAG_SESSION_MAX_DOCUMENTS` | `5` | Uploads in a session |
| `SCRAG_UPLOAD_MAX_BYTES` | `1000000` | Largest upload |
| `SCRAG_DOCUMENT_MAX_CHUNKS` | `200` | Most passages of an uploaded document |
| `SCRAG_PERSISTENCE_MAX_DOCUMENTS` | `300` | Uploads in all sessions together |
| `SCRAG_PERSISTENCE_MAX_SESSIONS` | `1000` | Live sessions |
| `SCRAG_JOB_WORKER_ENABLED` | `true` | Process uploads in this server |
| `SCRAG_JOB_MAX_ATTEMPTS` | `3` | Attempts before a job fails |
| `SCRAG_JOB_LEASE_SECONDS` | `120.0` | Time after which the job of a dead worker is taken over |
| `SCRAG_JOB_POLL_INTERVAL_S` | `30.0` | Pause between checks while jobs are pending |
| `SCRAG_SESSION_CLEANUP_INTERVAL_S` | `3600.0` | Shortest pause between deletions of expired sessions |

## Administrators

A JWT can take the place of the operator's token, for example from Supabase Auth. Set the subjects and one
of the two keys.

| Variable | Default | Meaning |
| --- | --- | --- |
| `SCRAG_ADMIN_SUBJECTS` | `[]` | Values of `sub` with the operator's rights |
| `SCRAG_AUTH_JWKS_URL` | unset | Address of the public keys, for asymmetric signatures |
| `SCRAG_AUTH_JWT_SECRET` | unset | Shared secret, for HS256 |
| `SCRAG_AUTH_ISSUER` | unset | Expected `iss` |
| `SCRAG_AUTH_AUDIENCE` | `authenticated` | Expected `aud` |

## Observability

| Variable | Default | Meaning |
| --- | --- | --- |
| `SCRAG_OTEL_EXPORTER` | `none` | OpenTelemetry traces: `none`, `console` or `otlp`. Needs the `otel` extra; set the collector with the standard `OTEL_EXPORTER_OTLP_*` variables |
| `SCRAG_OTEL_SERVICE_NAME` | `scrag-api` | Service name in the traces |
| `SCRAG_LLM_PRICES` | `{}` | List prices in USD per million tokens, for cost estimates: `{"model-id": {"input": 0.2, "output": 0.6}}` |
