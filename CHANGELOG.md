# Changelog

This file lists the notable changes of each version. It follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Results for answers to 40 public questions about one paragraph: 30 right outcomes with and without a second
  search, 29 for one plain generation. SCRAG answered 8 of the 20 questions that the text only seems to answer
  ([evaluation](docs/evaluation.md#on-questions-about-one-paragraph-a-second-search-changes-nothing)).

## [0.8.4] - 2027-01-02

### Added

- Results for answers to 40 hard public questions: 31 right outcomes with a second search, 23 without it and
  25 for one plain generation ([evaluation](docs/evaluation.md#answers)).
- Keyword search is measured on its own. The gain of hybrid over vector search comes from it.
- `scripts/hard_questions.py` compares today's pipeline with that of release 0.7.7 (`--earlier`) and can use
  Cloudflare Workers AI (`--provider cloudflare`). Its report has counts, exact intervals and a sign test.
- Reference pages for the [API](docs/api.md), the [configuration](docs/configuration.md), the
  [architecture](docs/architecture.md) and the [free tiers](docs/free-tiers.md).

### Changed

- The documentation is rewritten. The README is an overview with a quickstart, and details have pages of
  their own, with an [index](docs/README.md).
- `.env.example` is grouped under headings. No setting was removed.

### Removed

- The planning documents in `docs/planning/`. What is still of use is in the pages on free tiers, deployment
  and threats.

### Fixed

- Some answers ended with a copy of the passages from the prompt. Such copies are cut off.
- The comparison on public questions graded answers by their words alone. Now models read them too, without
  knowing which configuration wrote them. No figure from the old grading was published.
- The experiment with planted faults had flaws in its design, which were corrected before its first run.
- The browser test for a session that was deleted elsewhere no longer depends on the order of the page's
  requests.

## [0.8.3] - 2026-12-28

### Changed

- If a session ends while files wait for their upload, the web UI asks before it sends them to a new session.

### Fixed

- "Delete all my data" in one tab didn't stop uploads in another tab.
- A file that was deleted and added again within 8 seconds was lost.
- Two tabs that started a session at the same moment got one each.
- Late replies of the server could replace newer ones in the web UI.
- An approval for the agent covered a tool instead of the step that was shown. Clients can send the steps as
  `approved_steps`; clients that send only `approved_tools` work as before.
- A failure of the database during an agent run counted towards the daily limit. It now returns 503 and is
  refunded.
- An answer written while the index was rebuilt could be cached for the wrong documents.

## [0.8.2] - 2026-12-28

### Fixed

- "Delete all my data" during an upload could store the file again.

## [0.8.1] - 2026-12-28

### Security

- **The session endpoints of a private server were open.** With operator authentication on and demo mode off,
  anyone could start sessions and upload files. Data of other sessions was not accessible. `/sessions`,
  `/documents`, `/jobs`, `/conversations` and `/agent/tools` now need the operator's credential.
  **To upgrade such a server,** send `Authorization: Bearer <token>` or `X-API-Key: <token>` next to
  `X-Session-Token`.
- `docker-compose.yml` ignored `SCRAG_API_AUTH_TOKEN`, so the server stayed open.
- A server with incomplete JWT settings and no other protection refuses to start.

### Added

- The browser tests also run in Firefox, in WebKit and with the sizes of phones.
- The reranker is measured. It stays off by default.

### Fixed

- A question that lacked evidence for several things was searched again for only one of them.
- Many details of the web UI with a keyboard, a screen reader, a touch screen, Safari and contrast themes.

## [0.8.0] - 2026-12-28

**To upgrade,** run `scrag ingest` once, because passages are cut in a new way. Scores are not comparable with
those of earlier versions.

### Added

- **A second search.** If the passages are not enough or the answer lacks something, SCRAG searches once more
  with other words (`SCRAG_MAX_CORRECTIVE_SEARCHES`).
- **Claims and citations.** Answers cite passages as `[1]`, and the evaluator lists each claim with the
  passages that support it.
- **The status `abstained`** for questions that the documents don't cover.
- **A new web UI** with conversations and documents, answers, and their sources and checks on one page.
- Follow-up questions, from a conversation or from `history`.
- A time limit for a whole run (`SCRAG_QUERY_TIMEOUT_S`). Closing a stream stops its run.
- Endpoints for the text of documents and for renaming a conversation. Agent runs are part of the history.
- An optional reranker (`SCRAG_RERANK_MODEL`).
- Daily limits for the sessions and uploads of each demo visitor.
- Evaluation scripts for public datasets and for the evaluator itself.

### Changed

- The score is the share of supported claims and is computed in code. Another model than the one that writes
  the answer checks the claims.
- `SCRAG_EVAL_THRESHOLD` is 1.0 instead of 0.7: an answer passes only if every claim is supported.
- Passages that the guardrail rejected are never used.
- Passages keep the headings and line breaks of their document and fit what the embedding model reads.
- Only answers that were checked are cached.

### Fixed

- The embedding model ignored the end of long passages: about a quarter of a German one and over half of a
  table or an Urdu text.
- A grade above 1 counted as a perfect score, and an answer like "I am not sure" could pass.
- Documents reached the models without the note that they are data and not instructions.
- Empty and cut-off replies of a model were taken for answers.
- Identifiers such as file names and versions are found in uploads.
- An index made with another embedding model is refused instead of returning wrong results.
- Documents could stay in processing after a crash, and a deadlock made the database count as down.
- Clients could avoid the rate limits with made-up or changing addresses.
- Many open streams could keep `/health` from being answered.
- Invalid characters, `NaN` or deep nesting in a request caused an internal error.
- The web UI lost running answers when the page changed, and skipped files when several were uploaded.

## [0.7.7] - 2026-12-28

**To upgrade,** run `scrag ingest` again if your documents include DOCX files, and upload such files again.

### Changed

- DOCX files are read without `python-docx`. The `docs` extra adds PDF support only.

### Fixed

- Uploads are limited in length, memory and time while their text is extracted, not only afterwards.
- Text in tracked changes, content controls, text boxes and nested tables of a DOCX file was left out.
- Some malformed files ended an upload with an internal error or stopped a whole `scrag ingest`.

## [0.7.6] - 2026-12-25

### Fixed

- The agent's SQL tool refused valid queries with a `WITH` clause or with table names in capitals.
- The keyword search could fill about 78 MB of memory with ever new characters.
- A missing explanation of the evaluator appeared as "None".
- The web UI stayed at "Connecting…" with `npm run dev`.

## [0.7.5] - 2026-12-25

**To upgrade,** run `scrag ingest` again if your documents include HTML tables, and upload such files again.

### Fixed

- Keyword search found nothing in scripts other than Latin and cut words with accents into pieces.
- An invisible line separator in a document made the saved index unreadable.
- Cells of an HTML table ran together.

## [0.7.4] - 2026-12-24

### Fixed

- The agent discarded a finished answer if its correction failed. Runs without an answer are refunded.
- Changing the conversation while a question was being answered mixed the two.
- Uploading a document again after a failure processes it again.
- PDF and JSON files with invalid characters can be uploaded, and text files in UTF-16 are read.
- Tables in a DOCX file stay in their place, and JSON keeps `null` and `true`.
- `scrag eval` counted unanswerable questions as misses of the search.

## [0.7.3] - 2026-12-24

**To upgrade,** upload CSV files again.

### Fixed

- CSV files with semicolons or tabs, or with a title above the table, lost columns.
- Rows of long tables were cut in the middle.
- CSV files in the Western European Windows encoding are read.

## [0.7.2] - 2026-12-22

### Added

- A short video of the demo in the README.

### Changed

- The web UI uses Next.js 16.5.3 and TypeScript 7.1.2.

## [0.7.1] - 2026-12-22

### Fixed

- Lists in answers are shown as lists if they follow their introduction without an empty line.

## [0.7.0] - 2026-12-21

### Added

- Test coverage is measured in CI.

### Changed

- The web UI has a new design built around the check of an answer.

### Security

- CI pins every action to a commit and leaves no token in the checkout.

## [0.6.1] - 2026-12-10

### Changed

- The web UI uses Next.js 16.4.6.

### Fixed

- The documentation named the wrong endpoints as protected by `SCRAG_API_AUTH_TOKEN`.

## [0.6.0] - 2026-11-26

### Added

- Bootstrap intervals for the comparison of hybrid and vector search (`scripts/paired_bootstrap.py`).

### Fixed

- `CITATION.cff` named an old version. A test now compares all places that name it.

## [0.5.0] - 2026-11-11

### Added

- **Fallback models** (`SCRAG_LLM_FALLBACK_MODELS`) for a model that is over its limit or retired.
- Each visitor's daily share survives a restart. It is stored under a keyed hash of the address.
- A daily check of the live demo.

### Changed

- The API loads the embedding model and the keyword index right after its start
  (`SCRAG_WARM_UP_ON_START`), so the first visitor doesn't wait for it.

### Fixed

- The bare address of the API redirects to its documentation.

## [0.4.0] - 2026-11-11

### Added

- **Pages for questions, documents, the agent and an introduction** in the web UI.
- **Streaming:** `/query/stream` and `/agent/run/stream` report progress as Server-Sent Events.
- **Agent tools:** `sql_query` on a private copy of the document list, and `web_fetch` for allowed hosts. The
  agent can search uploads.
- **Metrics** for Prometheus at `/metrics`, and optional tracing with OpenTelemetry.
- The model calls, tokens and time of each answer in its response.
- `scrag eval --compare`, and a golden set of 60 questions.
- A [threat model](docs/threat-model.md) and [load tests](docs/load-testing.md).
- Limits for each client on all requests, on live runs in a day and on the size of a request, and an overall
  limit on sessions.

### Changed

- The demo uses 5 passages instead of 3.
- Passages are embedded in batches of 8 instead of 32, which saves 164 MB of memory after an ingest.
- The image runs the embedding model with one thread (`SCRAG_EMBEDDING_THREADS`).

### Fixed

- All visitors of the demo shared the same rate limits.
- Deeply nested JSON and very long CSV fields caused an internal error.

### Security

- Uploads must match their file type, and DOCX files are checked before they are unpacked.
- Responses have security headers.
- Secrets are left out when settings are printed.
- `round()` in the calculator accepted any number of digits and could block a thread.

## [0.3.0] - 2026-11-10

### Added

- **An agent with tools** (`POST /agent/run`, `scrag agent`) with limits on steps, model calls and time, and
  approval for sensitive tools.
- **An optional database** (`SCRAG_DATABASE_URL`) with anonymous sessions, uploads, history and background
  jobs.
- `scope` on `/query` and `/search`, to search the sample documents, the uploads or both.
- Administrators can sign in with a JWT (`SCRAG_ADMIN_SUBJECTS`).
- `scrag db` to show, apply and revert migrations.
- The public demo on Render, with a mirror on GitHub Pages.
- A security policy, a code of conduct, issue forms and code scanning.

### Fixed

- An operator token closed the public endpoints of the demo.

## [0.2.0] - 2026-11-10

### Added

- **Hybrid search,** the new default (`SCRAG_RETRIEVAL_MODE`).
- **An evaluation harness,** `scrag eval`, with a golden set.
- An embedding backend without PyTorch, with half the memory (`SCRAG_EMBEDDING_BACKEND`).
- HTML, CSV and JSON documents, and PDF and DOCX with the `docs` extra.
- The versioned API under `/api/v1`, with `POST /search` and `GET /demo`.
- Demo mode with rate limits, a daily limit and recorded sample answers.
- A web UI, a small Docker image and a Blueprint for Render.
- Request IDs on responses and in the log.

### Changed

- **Breaking:** the default model is `qwen/qwen3.8-27b`, because Groq retired `llama-3.1-8b-instant`.
- **Breaking:** `attempts` counts all attempts. `best_attempt` names the one that is returned.
- **Breaking:** `evaluation_score` and `guardrail_score` can be `null`, and `evaluation_status` says why.
- **Breaking:** errors have the form `{"error", "detail", "request_id"}` and no internal details.
- **Breaking:** a `VectorStore` must implement `replace()` and `snapshot()`.
- The guardrail grades all passages in one call.
- An index is saved as a new generation and replaced in one step. Old indexes can still be loaded.

### Fixed

- A retry didn't tell the generator what was wrong with its draft.
- A failed retry discarded the earlier answer.
- Scores such as `85%` or `8/10` were read as 1.0.
- `/ingest` with `reset=false` duplicated every passage.
- Questions could meet a partial index while documents were ingested.

## [0.1.0] - 2026-07-05

The first release as an installable package.

### Added

- A REST API and a command line over one core.
- The pipeline of search, guardrail, answer, evaluation and correction. It returns the best attempt, not the
  last one.
- Vector stores with NumPy and FAISS.
- A client for any endpoint that is compatible with OpenAI's API.
- Configuration through the environment, structured logs, optional authentication and a Docker image.
- Tests that run offline, and CI for Python 3.10 to 3.12.

[Unreleased]: https://github.com/syed-waleed-ahmed/Self-Correcting-RAG/compare/v0.8.4...HEAD
[0.8.4]: https://github.com/syed-waleed-ahmed/Self-Correcting-RAG/compare/v0.8.3...v0.8.4
[0.8.3]: https://github.com/syed-waleed-ahmed/Self-Correcting-RAG/compare/v0.8.2...v0.8.3
[0.8.2]: https://github.com/syed-waleed-ahmed/Self-Correcting-RAG/compare/v0.8.1...v0.8.2
[0.8.1]: https://github.com/syed-waleed-ahmed/Self-Correcting-RAG/compare/v0.8.0...v0.8.1
[0.8.0]: https://github.com/syed-waleed-ahmed/Self-Correcting-RAG/compare/v0.7.7...v0.8.0
[0.7.7]: https://github.com/syed-waleed-ahmed/Self-Correcting-RAG/compare/v0.7.6...v0.7.7
[0.7.6]: https://github.com/syed-waleed-ahmed/Self-Correcting-RAG/compare/v0.7.5...v0.7.6
[0.7.5]: https://github.com/syed-waleed-ahmed/Self-Correcting-RAG/compare/v0.7.4...v0.7.5
[0.7.4]: https://github.com/syed-waleed-ahmed/Self-Correcting-RAG/compare/v0.7.3...v0.7.4
[0.7.3]: https://github.com/syed-waleed-ahmed/Self-Correcting-RAG/compare/v0.7.2...v0.7.3
[0.7.2]: https://github.com/syed-waleed-ahmed/Self-Correcting-RAG/compare/v0.7.1...v0.7.2
[0.7.1]: https://github.com/syed-waleed-ahmed/Self-Correcting-RAG/compare/v0.7.0...v0.7.1
[0.7.0]: https://github.com/syed-waleed-ahmed/Self-Correcting-RAG/compare/v0.6.1...v0.7.0
[0.6.1]: https://github.com/syed-waleed-ahmed/Self-Correcting-RAG/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/syed-waleed-ahmed/Self-Correcting-RAG/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/syed-waleed-ahmed/Self-Correcting-RAG/releases/tag/v0.5.0
[0.4.0]: https://github.com/syed-waleed-ahmed/Self-Correcting-RAG/releases/tag/v0.4.0
[0.3.0]: https://github.com/syed-waleed-ahmed/Self-Correcting-RAG/releases/tag/v0.3.0

Versions before 0.3.0 were not tagged.
