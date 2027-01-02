# API reference

The API is served under `/api/v1`. An interactive version of this reference, generated from the code, is
at `/docs` on every server, for example on the [demo](https://scrag-api.onrender.com/docs).

- [Authentication](#authentication)
- [Endpoints](#endpoints)
- [Ask a question](#ask-a-question)
- [Search without a model](#search-without-a-model)
- [Run the agent](#run-the-agent)
- [Streaming](#streaming)
- [Sessions and uploads](#sessions-and-uploads)
- [Build the index](#build-the-index)
- [Errors](#errors)

## Authentication

Without `SCRAG_API_AUTH_TOKEN` and without JWT administrators, the API is open. Once one of them is set,
it depends on the mode:

| Access | Private server (demo mode off) | Public demo (`SCRAG_DEMO_MODE=true`) |
| --- | --- | --- |
| **open** | Everyone | Everyone |
| **user** | Operator only | Everyone, within rate limits and budgets |
| **operator** | Operator only | Operator only |

Send the operator's credential as `Authorization: Bearer <token>` or `X-API-Key: <token>`. A session has
a token of its own, sent as `X-Session-Token` next to it. The web UI can't send an operator credential,
so it works with an open server or a demo, not with a private one.

On a server with neither a credential nor demo mode, every route is open. Keep such a server on a network
you trust.

## Endpoints

| Method and path | Access | Purpose |
| --- | --- | --- |
| `GET /health` | open | Liveness, version, models and size of the index |
| `GET /demo` | open | Sample questions, limits, today's remaining budget and available features |
| `POST /query` | user | Answer a question with the self-correcting pipeline |
| `POST /query/stream` | user | The same, as a stream of events |
| `POST /search` | user | Ranked passages, without a language model |
| `POST /agent/run` | user | Plan, use tools, write and verify |
| `POST /agent/run/stream` | user | The same, as a stream of events |
| `GET /agent/tools` | user | The agent's tools with their permissions and input schemas |
| `GET /samples`, `GET /samples/{name}` | user | The indexed documents, and the text of one |
| `POST /ingest` | operator | Build or update the index from the documents folder |
| `GET /metrics` | operator | Prometheus metrics |

These routes also answer without the `/api/v1` prefix. The following ones need a database
(`SCRAG_DATABASE_URL`) and exist only under `/api/v1`:

| Method and path | Access | Purpose |
| --- | --- | --- |
| `POST /sessions` | user | Start an anonymous session. The token is returned once |
| `GET`, `DELETE /sessions/me` | user | Usage and limits; delete the session with all its data |
| `POST /documents` | user | Upload a file (multipart field `file`). Answers `202` with a job |
| `GET /documents`, `GET /documents/{id}` | user | Uploaded documents and their status |
| `GET /documents/{id}/content` | user | The extracted text of a document |
| `DELETE /documents/{id}` | user | Delete a document and its passages |
| `GET /jobs/{id}` | user | Status of the processing of an upload |
| `GET /conversations`, `GET /conversations/{id}` | user | Saved conversations |
| `PATCH`, `DELETE /conversations/{id}` | user | Rename (`{"title": "..."}`) or delete one |
| `GET /admin/stats` | operator | Row counts |

## Ask a question

`POST /query`

| Field | Default | Meaning |
| --- | --- | --- |
| `query` | required | The question, up to 4,000 characters (300 on the demo) |
| `top_k` | `SCRAG_TOP_K` | Passages to retrieve |
| `scope` | `samples` | `samples`, `session` (your uploads) or `all` |
| `conversation_id` | none | Continue a saved conversation. Needs a session |
| `history` | none | Up to three earlier turns as `{"question", "answer"}`, for clients that keep the conversation themselves. Ignored with a `conversation_id` |
| `use_cache` | `true` | `false` forces a live run where a recorded or recent answer exists |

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
    {
      "number": 1,
      "score": 1.0,
      "citations": [1],
      "missing": "",
      "judge_model": "openai/gpt-oss-120b",
      "claims": [{ "text": "k1 controls term-frequency saturation, ...", "supported": true, "documents": [1] }]
    }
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

`[1]` in an answer is the first entry of `used_chunks`, in every attempt.

| `evaluation_status` | Meaning | Score |
| --- | --- | --- |
| `passed` | Every claim is supported, or at least the share that `SCRAG_EVAL_THRESHOLD` asks for | yes |
| `below_threshold` | At least one claim has no support. The claims say which one | yes |
| `abstained` | The answer says that the documents don't cover the question | `null` |
| `unavailable` | The evaluator failed, so the answer is unchecked | `null` |
| `skipped` | Nothing was retrieved | `null` |

`passed` means that a model found a passage for each claim. It is a signal, not a proof.

Other fields worth knowing:

- `standalone_question` is the question that a follow-up was rewritten into.
- `cached`, `cached_at` and `cache_source` label an answer that was recorded (`sample`) or given recently
  (`recent`).
- `usage` has the model calls and tokens reported by the provider. `estimated_cost_usd` is filled only if
  `SCRAG_LLM_PRICES` is set.
- `guardrail_failed: true` means that the passages could not be graded and were used as found.
- `conversation_id` and `history_saved` are set when the request has a session.

## Search without a model

`POST /search` takes `query`, `top_k` and `scope`, and returns `chunks` with their scores: `score` is the
cosine similarity, `keyword_score` the BM25 score and `fusion_score` the fused rank score.

## Run the agent

`POST /agent/run` takes `task` (up to 1,000 characters), `scope`, `conversation_id` and `history`. The
response has the `plan`, each tool call in `steps`, the `evidence` behind the citations, the
`verification` with its claims, a `trace`, and the `usage` and `limits` of the run.

A sensitive tool needs approval. The first response then has the status `awaiting_approval` and the plan.
Send the request again with `approved_tools`, and with `approved_steps` to approve exactly the steps that
were shown and nothing else.

## Streaming

The `/stream` routes answer with Server-Sent Events:

| Event | Data |
| --- | --- |
| `progress` | One per stage of the pipeline, or per entry of the agent's trace |
| `result` | The same body as the plain endpoint. Ends the stream |
| `error` | The usual error body with an additional `status`. Ends the stream |

Validation, rate limits and session checks happen before the stream starts and answer with an ordinary
HTTP status. Closing the connection stops the run before its next model call.

```bash
curl -N -X POST localhost:8000/api/v1/query/stream \
     -H 'content-type: application/json' -d '{"query": "What is hybrid search?"}'
```

## Sessions and uploads

```bash
API=http://localhost:8000/api/v1

curl -s -X POST $API/sessions                                    # returns the token once
curl -s -X POST $API/documents -H "X-Session-Token: scs_..." -F file=@notes.md
curl -s $API/documents -H "X-Session-Token: scs_..."             # wait for the status "ready"
curl -s -X POST $API/query -H "X-Session-Token: scs_..." \
     -H 'content-type: application/json' -d '{"query": "...", "scope": "session"}'
```

Supported files are `.txt`, `.md`, `.html`, `.csv`, `.json`, `.docx` and, with the `docs` extra, `.pdf`.
The content must match the extension. With a session, `/query` and `/agent/run` save the turn and return a
`conversation_id` to continue with.

Another session's documents, jobs and conversations answer `404`, like ones that don't exist.

## Build the index

`POST /ingest` takes `{"reset": true}` (the default) to rebuild the index, or `{"reset": false}` to skip
unchanged documents, embed changed ones again and add new ones. Nothing is deleted in the second case. The
response counts `added_documents`, `updated_documents` and `skipped_documents`.

One ingestion runs at a time; another request gets `409`. Rebuild the index after a change of
`SCRAG_EMBEDDING_MODEL`.

## Errors

Every error except a failed request validation has one shape. `X-Request-ID` is on every response and in
the server's logs.

```json
{
  "error": "llm_error",
  "detail": "The language model provider request failed. Please retry.",
  "request_id": "3f9c..."
}
```

| Status | `error` | When |
| --- | --- | --- |
| 400 | `invalid_query`, `query_too_long` | The question is blank or too long |
| 401 | `unauthorized`, `session_required` | The operator's credential or the session token is missing or wrong |
| 403 | `forbidden` | The route is for the operator |
| 404 | `not_found` | No such resource in this session |
| 409 | `index_empty`, `documents_not_found`, `no_documents` | There is nothing to search or to index |
| 409 | `ingest_in_progress` | Another ingestion is running |
| 409 | `session_quota_exceeded` | The session has as many documents as it may have |
| 411 | `length_required` | An upload has no `Content-Length` |
| 413 | `upload_too_large`, `payload_too_large`, `document_too_long` | A file, a request body or the extracted text is over its limit |
| 415 | `unsupported_file_type` | The type is not supported, or the content doesn't match it |
| 422 | `unreadable_document` | The file could not be read. Invalid fields also answer `422`, in FastAPI's own format |
| 429 | `rate_limited`, `demo_budget_exhausted` | Too many requests, or the demo's live answers of the day are used up |
| 429 | `client_quota_exceeded`, `client_session_quota_exceeded`, `client_upload_quota_exceeded` | This visitor's share of the day is used up |
| 500 | `internal_error`, `configuration_error`, `embedding_error`, `embedding_dimension_mismatch`, `index_incompatible` | The server or its configuration |
| 502 | `llm_error`, `llm_model_unavailable`, `llm_empty_reply` | The model provider failed |
| 503 | `llm_not_configured`, `llm_rate_limited` | No key is set, or the provider's limit is reached |
| 503 | `persistence_disabled`, `database_unavailable`, `storage_full`, `session_capacity` | The database is off, down or full |
| 504 | `run_timeout` | The run took longer than `SCRAG_QUERY_TIMEOUT_S` |

Responses with `429`, and some with `503`, carry `Retry-After`.
