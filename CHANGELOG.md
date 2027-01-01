# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `scripts/hard_questions.py --earlier DIR` compares today's pipeline with release 0.7.7 as it was,
  with its own chunks, prompts and models: the version that could not search again or check single
  claims. Its source is pinned by a fingerprint.
- `scripts/hard_questions.py --provider cloudflare` asks the same models on Cloudflare Workers AI,
  whose free allowance is separate from Groq's.
- The report of that comparison counts the grades of each configuration, names beside every
  interval the questions on which the two configurations differ (with an exact sign test), and
  sets the evidence that a second search finds against the first search with as many passages.
- It also gives each share with its count and the exact interval that 40 questions leave, what
  became of the questions of each kind (a sample has as many of each kind, which is not the
  dataset's mix), on how many questions the pipeline searched again, and which answers could not
  be made. For the interval of a difference, the questions of each kind are resampled on their own.
- The search-only report on those two sets measures keyword search alone beside dense and hybrid
  search. It finds as much as hybrid search on SQuAD 2.0 and a little more on MultiHop-RAG, so the
  gain of hybrid over dense search there is the keyword half's (`docs/evaluation.md`).

- Results for the answers to 40 questions of MultiHop-RAG (`docs/evaluation.md`,
  `data/eval/reports/multihop.json`): 31 right outcomes with the second search, 23 without it and
  25 for one plain generation, with what these figures do not show.

### Changed

- `.env.example` has one structure with headings; no setting was removed.
- The documentation describes SCRAG as it is, in one flow, instead of what each part was before:
  the README's features are grouped by subject, the evaluation and load-testing pages give the
  result and the reason for each choice, and the decision records and the risk register name no
  project phases. Earlier states stay in this changelog and where a comparison needs them.
- Corrected there: the names in the web UI (deployment guide), the model calls per answer and the
  free limits, the number of queries in a second search (threat model), and the memory of the image.
- The section on the test of the evaluator says what its figures rest on: whose answers the
  sample holds, that half of them have a marked part by design against 18% in the dataset (so
  precision and F1 depend on that share), that the annotators' marks have gaps, and that the old
  judge's row is release 0.7.7's prompt and threshold under today's model settings.

### Fixed

- Some answers ended with passages from the prompt: the model finished its answer and went on with
  the documents that it had been given, until the length limit (3 of 40 questions in a test on news
  articles). Such copies are now cut off, in answers and in agent runs, and an answer that was
  complete before them no longer counts as cut off.
- The comparison on SQuAD 2.0 and MultiHop-RAG graded answers by their words alone. An answer
  that says yes or no in other words ("the focus has not changed") counted as declined, a refusal
  with the word "no" could count as right, and any remark on what the documents do not cover made
  a wrong answer a refusal. Now a small model also reads each answer without knowing which
  configuration wrote it, and a second one decides where it and the word rule differ
  (`scripts/answer_scoring.py`). On a yes-or-no question the models are not shown the dataset's
  answer and say which of the two the answer gives. No figure from that comparison had been
  published.
- A checkpoint of that comparison is refused when the grading, the sample or a setting that
  decides an answer has changed, so results of two definitions are never averaged.
- The test of the evaluator sets the new judge against the old one at its best threshold in
  hindsight. Where several thresholds were equally good, which is usual with few answers, the
  rounding of two equal numbers decided which one, and with it the recall and F1 of that row.
  Now the one with the best F1 is taken (`scripts/judge_benchmark.py`).
- The experiment with planted faults (`scripts/fault_injection.py`) had flaws that were found
  before its first run. The document with orders for the model held no answer, so the guardrail
  could drop it as off-topic and nothing was tested: now the orders end the passage with the
  answer. No run was without a fault: now one is, as the control. Every wrong draft had a value
  that is in no document, the easiest error to catch: now a second kind has a value from the
  documents. Answers were classed by a search for values, which a refusal phrase or an ordinary
  spelling misled: now they are graded like the answers to the hard questions, and every row
  keeps the whole answer. The report gave a bootstrap interval over 16 values: now it gives
  counts with exact intervals, and the questions on which two kinds of run differ with an exact
  sign test.

## [0.8.3] - 2026-12-28

### Changed

- The README describes the new demo video, recorded with 0.8.2.
- A file that is added to a session that has ended is not sent to a new session by itself any more.
  The web UI says that the session has ended and offers to send it again.

### Fixed

- **"Delete all my data" in one tab didn't stop the uploads of another.** Files that still waited
  there went to a new session. Now they stop, and wait for the person to send them again.
- When "Delete all my data" failed, a document or conversation deleted just before stayed on the
  server and was missing from the list. It can be undone again, or is deleted when its time is up.
- An error message about something else ended the time to undo a deletion at once.
- Two tabs that started a session at the same moment got one each, and what was in the first could
  not be seen or deleted any more. They now share one.
- In the web UI, an older answer of the server that arrived late could replace a newer one: a new
  document was missing from the list, a deleted conversation was back, or a question asked in a
  reopened conversation disappeared.
- **A file that was deleted and added again within 8 seconds was lost.** The deletion waits that long
  for an Undo and then hit the new upload. For a file that could not be processed, the web UI even
  gives the advice to do this. Now adding it again brings it back, and an upload waits for a deletion
  that is under way.
- Uploading a file again at the moment in which its failed copy was deleted answered 500.
- If a worker died after it had stored a document's passages, the document could end as failed
  although it was complete.
- An approval of the agent covered a tool, not the step that was shown. The plan is made again after
  it, and could then rebuild the index from scratch although the person had approved an update. The
  web UI now sends the steps that were shown (`approved_steps`), and a different one needs a new
  approval. Private servers only: the tool is off on the demo. API clients that send only
  `approved_tools` work as before.
- When the database failed during an agent run, the run ended with "no usable evidence" and was
  charged. It now answers 503 and is refunded, like a question.
- An answer written while the index was rebuilt could be cached for the wrong documents.

## [0.8.2] - 2026-12-28

### Fixed

- **"Delete all my data" during an upload could store the file again.** The upload that was still
  running found its session gone, started a new one and sent the file there. Deleting everything
  now stops the uploads first, and a stopped upload never starts a session.

## [0.8.1] - 2026-12-28

### Security

- **The session routes of a private server were open.** With operator auth
  (`SCRAG_API_AUTH_TOKEN` or JWT admins) and demo mode off, anyone who could reach the server
  could start sessions and upload files, although `/query` and `/search` refused them. Nobody
  could reach the data of another session. `/sessions`, `/documents`, `/jobs` and `/conversations`
  now need the operator's credential too, and so does `/agent/tools`, which names the hosts that
  `web_fetch` may read.
  - **What to change on such a server:** a client that uses sessions must send
    `Authorization: Bearer <token>` or `X-API-Key: <token>` on these routes, next to
    `X-Session-Token`. Nothing changes on the demo or on a server without operator auth.
  - The web UI can't send the credential. Its uploads worked on such a server, and its questions
    failed; now both are refused, and the page says that the server is private.
- `docker-compose.yml` passes `SCRAG_API_AUTH_TOKEN` to the server. Before, a token in `.env` was
  ignored there without a word, and the server stayed open.
- A server with only half of the JWT settings (keys without `SCRAG_ADMIN_SUBJECTS`, or the other way
  round) and no other protection doesn't start any more, and says what is missing. Before, it
  started and was open.

### Added

- The browser tests also run in Firefox, in WebKit (Safari's engine) and as an Android phone and an
  iPhone. New ones cover the keyboard, touch, focus, announcements and contrast themes.
- The reranker is measured. It finds slightly more for questions with one fact and clearly less for
  questions that need several passages, so it stays off by default (`docs/evaluation.md`).

### Fixed

- In the web UI on phones, the Undo after a deletion lay under the open menu, out of reach until
  its time was up. The menu now has its own.
- In Safari, closing a panel or dialog of the web UI lost the place on the page for the keyboard
  and screen readers. It goes back to the button that opened it.
- Closing the sources on a phone no longer opens the keyboard.
- With the keyboard, Undo could hardly be reached in its 8 seconds. It now gets the focus and
  waits, and afterwards the focus goes back.
- Screen readers hear what happens while a menu or dialog is open, for example that a document is
  ready, and what "Delete all my data" removes.
- Links and lists in the web UI are large enough for a finger on tablets, not only on phones.
- Windows contrast themes show which mode, theme and tab is chosen. With reduced motion, passages
  no longer scroll smoothly into view.
- In Safari, the Enter that accepts a suggestion while typing Japanese or Chinese no longer sends
  the question, and an export no longer depends on how fast the download is allowed.
- A question that lacked evidence for two or more things was searched again for only one of them,
  and the answer then said that the documents don't cover the rest. Now each missing thing gets its
  own search in the same round. The number of model calls stays the same.
- The test that guards against slow parsing of a hostile table now measures how the cost grows, not
  the seconds it takes, so it no longer fails on a slow machine.

## [0.8.0] - 2026-12-28

### Added

- A new web UI: one workspace instead of four pages. Conversations and documents are on the left,
  questions and answers in the middle, sources and checks on the right. On a phone the side panels
  open over the page.
- Each number in an answer previews its passage and opens it highlighted in the whole document.
  Unsupported claims are underlined, and the checks show every claim, search and draft.
- In the web UI: Stop, retry with the same settings, export as Markdown, and conversations that can
  be searched, renamed and deleted with undo.
- A run can search again. If the passages are not enough, or the answer lacks something, SCRAG
  searches once more with other words and adds what it finds (`SCRAG_MAX_CORRECTIVE_SEARCHES`).
  Until now it could only write the same evidence up again.
- Answers cite their passages as `[1]`, and the evaluator lists every claim with the passages
  that support it. Responses contain the claims, the searches, the rejected passages and the
  model that judged.
- The status `abstained`: the documents don't cover the question, and the answer says so.
- Follow-up questions such as "And for students?" are understood from the conversation, or from
  `history` without a session, also by the agent.
- Closing a stream stops the run before its next LLM call. A `/query` has a time limit as a whole
  (`SCRAG_QUERY_TIMEOUT_S`).
- Agent runs are saved to the conversation. New endpoints: the text of an uploaded document
  (`GET /documents/{id}/content`) or a sample document (`GET /samples/{name}`), and
  `PATCH /conversations/{id}` to rename one.
- An optional reranker (`SCRAG_RERANK_MODEL`, off by default).
- Daily limits per demo client on new sessions (10) and uploads (20):
  `SCRAG_DEMO_CLIENT_DAILY_SESSIONS` and `SCRAG_DEMO_CLIENT_DAILY_UPLOADS`.
- A benchmark of the evaluator on answers that people labelled (RAGTruth), question sets from
  SQuAD 2.0 and MultiHop-RAG, and runs with planted faults (`scripts/`). `scrag eval --checkpoint`
  continues after a daily limit, and `--configs` accepts `no_search`.
- Browser tests of the web UI in CI, with its layout at three widths and its accessibility.

### Changed

- The score is the share of supported claims, computed in code, and comes from another model than
  the answer (`openai/gpt-oss-120b`). Scores are not comparable with those of earlier versions.
- `passed` means that every claim is supported: `SCRAG_EVAL_THRESHOLD` is 1.0 by default, it was
  0.7. On labelled answers the old limit let most wrong ones pass.
- Passages that the guardrail rejected are no longer used when it rejects all of them.
- Chunks are contiguous pieces of the document with their line breaks and headings, start between
  words, and fit into what the embedding model reads. Run `scrag ingest` once for an existing index.
- Only checked answers are cached: `passed` and `abstained`.

### Fixed

- The embedding model ignored everything after 256 tokens of a chunk, which was about a quarter of
  a German one and over half of a table or an Urdu text. That text could not be found by meaning.
- An answer that says something true but not what was asked no longer passes.
- Uploads are found by file names, versions and other identifiers, also inside a path.
- A database deadlock no longer makes the server treat the database as down for 30 seconds: the
  transaction is repeated.
- A crash can no longer leave a document "processing" for good, a long job is not started twice,
  and expired sessions are also deleted while the server only answers questions.
- An upload to a session that was deleted meanwhile answers 404 instead of 500, and a run refunded
  after midnight UTC is credited to the day it was charged.
- Evaluations no longer count a run as a result when a rate limit kept the guardrail or the
  evaluator from working.
- A grade above 1, such as `3` of 10, counted as a perfect score, and an answer like "I am not
  sure" could pass.
- Documents reached the guardrail, the generator and the evaluator without the note that they are
  data, not instructions.
- An empty reply, or one cut off at the token limit, was taken for an answer. Reasoning that ended
  with a lone `</think>` was shown to the reader.
- About 40 open streams or slow requests could keep `/health` from being answered.
- HTML files keep the text after their last tag, and the words of neighbouring blocks such as
  `article` and `main` no longer run together.
- An index records its embedding model. One made with another model is refused instead of returning
  wrong results, and `scrag ingest --no-reset` no longer overwrites an index that it can't load.
- Rate limits read every `X-Forwarded-For` line, count an IPv6 client by its /64 network, and can't
  be avoided with made-up addresses.
- Input with `NaN`, half a Unicode character or very deep nesting gets a 422 instead of a 500, and
  half a character written by a model no longer breaks the response.
- Clients can no longer create metric labels with invented methods.
- The web UI can read `Retry-After` from another origin.
- The web UI kept waiting on a dead connection, lost a running answer when the page changed, and
  showed the previous answer under a new question.
- Uploading several files at once skipped some of them and showed only the last error. The queue
  now waits for the rate limit, and each file has its own result.
- An expired session no longer blocks the sample questions, and an old tab no longer ends the
  session of a newer one.
- An answer is no longer lost with an internal error when its session was deleted meanwhile.

## [0.7.7] - 2026-12-28

### Changed

- Reading DOCX files no longer needs `python-docx`, so they work without the `docs` extra,
  which now adds PDF support only.
- The README's picture of the demo video comes from the new video.

### Fixed

- Uploads are held to a length, memory and time limit while their text is extracted, not only
  afterwards. A file with more text than an upload may contain is refused with
  `document_too_long`.
- DOCX files keep text that was inserted with tracked changes, and text in content controls,
  text boxes and tables inside tables. All of it was left out without a warning, so "The fee is
  500 EUR" could be indexed as "The fee is". Deleted text stays out, and a merged cell counts
  once in its row. DOCX files that are already indexed need a new `scrag ingest`; delete
  uploaded ones and upload them again.
- A malformed PDF, JSON or DOCX file is reported as unreadable. Some of them ended an upload
  with an internal error, and one such file stopped a whole `scrag ingest`.

## [0.7.6] - 2026-12-25

### Fixed

- The agent's `sql_query` tool counts the rows of a subquery named in a `WITH` clause, and
  accepts `count(*)` on a table written in capitals. It answered "not authorized" to queries
  such as `WITH s AS (SELECT DISTINCT source FROM chunks) SELECT count(*) FROM s`.
- Keyword search remembers at most 10,000 characters. Questions made of ever new Unicode
  characters could fill about 78 MB of the server's memory, which nothing released.
- An evaluator that gives no explanation (`null`) no longer makes the answer's explanation
  read "None", which was also sent to the generator as the critique.
- With `npm run dev`, the web UI gets past "Connecting…". The development build dropped the
  answer of the API's health check and never asked again; the published pages were not affected.

## [0.7.5] - 2026-12-25

### Fixed

- A document that contains an invisible line separator (U+2028, U+2029 or U+0085) no longer
  makes the whole saved index unreadable. `scrag ingest` reported success, but after a restart
  the index was empty. Indexes that are already saved can be read again without a new ingest.
  `scrag eval` accepts these characters in its question files too.
- The cells of an HTML table stay apart: a row reads `Basic | 10 | 50`, as in DOCX files. When
  the cells shared a line in the file they became `Basic1050`, so answers could use wrong
  numbers and keyword search did not find the words. Each term and definition of a list has a
  line of its own. HTML files that are already indexed need a new `scrag ingest`; delete
  uploaded ones and upload them again.
- Keyword search finds words in every script. For Russian, Greek, Urdu, Chinese and all other
  text outside a-z it found nothing, and it cut words with accents into pieces, so "Größe"
  also matched "Straße". Text without spaces between words, such as Chinese, Japanese or Thai,
  is matched by pairs of characters. In uploaded documents, where Postgres does this search,
  such text is found only by a whole phrase between two punctuation marks. English text is
  searched as before, and saved indexes need no new ingest.

## [0.7.4] - 2026-12-24

### Fixed

- The agent no longer throws away a finished answer. When its one correction could not be
  written or checked (provider down, call or time limit), the whole run was reported as
  failed; now the first answer is returned with its own verdict.
- An agent run that passes its time limit while planning ends as failed with
  "limit reached". It answered with an internal error, and the visitor's share of the daily
  budget stayed spent. Any run without an answer is now refunded.
- Opening another conversation, or starting a new one, while a question is being answered no
  longer mixes the two: the answer is saved where it was asked and does not appear in the
  other conversation.
- The documents page goes on refreshing after a failed request. One lost response left a
  document at "Processing" until the page was reloaded.
- Uploading a document again after its processing failed processes it again. Before, the
  failed one was kept as a duplicate until it was deleted.
- A PDF or JSON file whose text contains NUL characters or half of a surrogate pair can be
  uploaded; it failed with an internal error.
- Numbered lists in answers keep counting when an item has bullets under it, instead of
  starting at 1 again.
- Tables in a DOCX file stay between the paragraphs around them, instead of all moving to the
  end. JSON files keep `null` and `true` (they became `None` and `True`), and text files in the
  Windows encoding or in UTF-16 are read instead of refused.
- `scrag eval`: questions the corpus cannot answer no longer count as retrieval misses or as
  full keyword coverage, a sample never holds the same question twice, and an outage during an
  agent run is reported as an error instead of a wrong answer. The published results do not
  change: their question set has a source and keywords for every question.

## [0.7.3] - 2026-12-24

### Changed

- The planning documents and the threat model state Groq's current free limits
  (10 requests per minute and 100 per day for each model, down from 30 and 1,000), and the
  December cost check is recorded: every service in use is at $0.

### Fixed

- The deployment guide says that GitHub starts the daily live check hours after its
  scheduled time and sometimes skips a day, and the README's project structure lists the
  sample documents, the logging module and the bootstrap script.
- A CSV file no longer loses columns without a word. Only commas were understood, so a
  semicolon file such as Excel writes in much of Europe kept `12` of the price `12,50` and
  dropped the columns after it; tab-separated files and files with a title above the table
  lost cells too. The separator is now recognised, a title stays a line of its own, and a cell
  without a column name is kept as `column 3: ...`. Documents uploaded before this release
  keep their old text: delete them and upload them again.
- The rows of a long table are no longer cut in the middle. With 14 columns, 26 of 120 rows
  were in no chunk as a whole, so values could lose the row they belong to.
- CSV files in the Western European Windows encoding are read instead of refused, and the
  byte order mark that Windows programs write no longer breaks JSON files or ends up in the
  first column's name.

## [0.7.2] - 2026-12-22

### Added

- The README links to a short silent video of the live demo.

### Changed

- The web UI's dependencies move to their current releases (Next.js 16.5.3,
  TypeScript 7.1.2), the pre-commit hooks to Ruff 0.17.8 and pre-commit-hooks 6.0.0,
  and the CodeQL and Pages actions to their latest patch releases.

### Fixed

- The docs match the code and the live setup again: the deployment guide names both
  services of the Blueprint and both values it asks for, the deployment plan has the
  client-IP header in use (`cf-connecting-ip`), the threat model lists Codecov's action
  and Neon's 1 GB, the README's error table gains `embedding_error` and
  `payload_too_large`, and the planning documents record finished work as done.

## [0.7.1] - 2026-12-22

### Fixed

- An answer's list now renders as a list when the model writes it straight after its
  lead-in line ("It returns:" and then "* the answer" on the next line); before, the
  lines showed with their asterisks as one paragraph.

### Changed

- The README's architecture diagram is drawn in Mermaid, so GitHub renders it, instead
  of as text art.
- The README's two screenshots of the live demo show the redesigned interface, from
  live runs on 2026-12-21 and 2026-12-22.

## [0.7.0] - 2026-12-21

### Added

- CI measures test coverage and reports it to Codecov (#33).

### Changed

- **The web UI has a new design built around the self-check.** An answer is set on a
  sheet whose margin carries the evaluator's grade; an attempt it sent back follows as
  a struck draft with the critique that rejected it, and the pipeline log and the
  agent's trace mark those moments in vermilion, the one colour kept for them. The
  rest is quiet: blue-black ink on a light grey page (a dark variant follows the
  system setting), Schibsted Grotesk for the interface and Newsreader for text a model
  wrote or a document it read, both self-hosted through `next/font`. Every page has
  one `h1`, text is at least 14px, and the colour roles hold WCAG AA contrast in both
  themes. No behaviour, route or API call changed.
- The web UI's link preview image (`web/public/og.jpg`) and the repository's social
  preview image show the new design.
- The local development setup uses Python 3.12, the version CI and
  the Docker image run.
- `.gitignore` also covers private keys and certificates, machine-local
  tool settings, editor and OS files, logs, and the caches and build
  output of the project's toolchain.

### Security

- CI pins every action to a full commit SHA, with a version comment that
  Dependabot updates, and `actions/checkout` no longer leaves the job token in the
  local git config (`persist-credentials: false`).

## [0.6.1] - 2026-12-10

### Changed

- **The web UI moves to Next.js 16.4.6** (from 16.4.5), with `@types/node` 22.20.7 and
  `@types/react` 19.3.3 (#30).

### Fixed

- **The README described the API token's reach and the configuration list wrongly.**
  Outside demo mode `SCRAG_API_AUTH_TOKEN` protects `/search`, `/query`, `/agent/run`
  and their `/stream` variants, `/ingest`, `/metrics` and `/admin/stats`, not only
  `/query` and `/ingest`; the same comment in `config.py` and `.env.example` is
  corrected. `.env.example` holds the common settings and `src/scrag/config.py` the
  full list. The error table gains `client_quota_exceeded`, `llm_model_unavailable`
  and `session_capacity`, and the scaling notes say guardrail scoring is one batched
  call by default (#31).

## [0.6.0] - 2026-11-26

### Added

- **How sure the hybrid-retrieval gain is.** `scripts/paired_bootstrap.py`
  computes paired bootstrap intervals for hybrid minus dense from the
  per-question reports, now committed in `data/eval/reports/`. No interval
  excludes zero, and the recall@5 gain is two questions; `docs/evaluation.md`
  says so beside the averages.

### Removed

- **The generated code graph** (`graphify-out/`) is no longer tracked.

### Fixed

- **The README's feature list gave the old test count.** It said 236 tests
  while the Development section, and `pytest --collect-only`, give 341.
- **`CITATION.cff` still said 0.4.0**, so GitHub's "Cite this repository" gave
  the wrong version for 0.5.0. A new test (`tests/test_version.py`) checks that
  `pyproject.toml`, `scrag.__version__`, `CITATION.cff`, `web/package.json`,
  its lockfile and the newest CHANGELOG release all agree.

## [0.5.0] - 2026-11-11

### Added

- **Fallback models** (`SCRAG_LLM_FALLBACK_MODELS`). When a model is rate
  limited or no longer served (404 or `model_decommissioned`), the same call
  is retried on each fallback in order; other errors still fail at once. The
  demo falls back from `qwen/qwen3.8-27b` to `openai/gpt-oss-120b`. Groq's free
  quotas are per model, so this also adds headroom. Verified against Groq's real
  "model not found" error.
- **Each visitor's daily share survives restarts.** With a database it is kept
  in `scrag.usage_counters`, like the global budget. The free instance restarts
  after every 15-minute sleep, which used to hand everyone a fresh share.
  - Keys are a keyed hash (HMAC-SHA256, `SCRAG_CLIENT_KEY_SECRET`) of the
    address, never the address itself.
  - The rows are deleted after a day, and the About page says so.
  - Verified live by restarting the service: a visitor with 9 of 10 runs left
    still had 9 on the new process (a share kept in memory would show 10).
- **Daily live check** (`.github/workflows/live-check.yml`). Once a day it
  smoke-tests the live API and the web UI on both hosts, using a recorded
  sample answer, so it spends no live budget. A failed scheduled run makes
  GitHub email the maintainer.

### Changed

- **The API warms up right after it starts.** In the background, it loads the
  embedding model and builds the keyword index with one search.
  - Before this, the first visitor after every deploy or wake-up paid for both.
    On the live demo, retrieval took 4.6 s for that first search and about
    0.15 s afterwards.
  - Locally, the first real search drops from 1.5 s to 4 ms.
  - The server answers health checks while warming. Both embedders now load
    under a lock, so a request that arrives meanwhile waits for the same load
    instead of starting a second one.
  - Opt out with `SCRAG_WARM_UP_ON_START=false`.
- **Dependabot runs monthly instead of weekly**, so an unattended repository
  gets a few grouped update PRs a month. Security updates still open as soon
  as an advisory is published.
- **Maintenance guide** in `docs/deployment.md`: what runs on its own and what
  needs the maintainer (update PRs, a failed live check, a retired model, the
  monthly cost check, re-enabling the live check after 60 quiet days).

### Fixed

- **The bare API URL returned 404.** The README links
  https://scrag-api.onrender.com, which answered `not_found`; it now redirects
  to the interactive docs at `/docs`. Found by checking every link in the docs
  against the live deployment.

## [0.4.0] - 2026-11-11

### Added (Phase 7: security hardening, quotas, load tests)

- **Threat model** (`docs/threat-model.md`): STRIDE per trust boundary, with
  the test behind every mitigation and the residual risks. **ADR 0011**.
- **Agent tools, read-only by construction:**
  - `sql_query`: one SQLite SELECT over a private in-memory catalog of the
    knowledge base (`documents`, `chunks`). An authorizer allows only reads of
    those tables and pure functions; `query_only`, a 1 s budget, row and value
    caps.
  - `web_fetch` (off unless `SCRAG_HTTP_TOOL_ALLOWED_HOSTS` is set):
    - HTTPS GETs to allow-listed hosts;
    - private, loopback, link-local, CGNAT and IPv4-embedding IPv6 addresses
      refused after DNS;
    - the connection pinned to the checked address;
    - redirects re-checked at every hop;
    - uncompressed text only, with size and time caps.
- **Upload validation:**
  - content sniffing: a PDF needs its header, a DOCX must be a real DOCX
    container, and text can't contain NUL bytes;
  - DOCX zip-bomb checks from the ZIP directory, before anything is inflated;
  - a 30 s PDF extraction budget.
- **Quotas:**
  - a per-client flood guard on all requests, before routing (demo; health
    exempt);
  - each client's daily share of live runs (`SCRAG_DEMO_CLIENT_DAILY_RUNS`,
    default 10), shown in the UI next to the global budget;
  - a global cap on live sessions (`SCRAG_PERSISTENCE_MAX_SESSIONS`);
  - a body-size cap on every request (`SCRAG_MAX_REQUEST_BYTES`, 64 KiB).
- **Security headers** on API responses: `Cache-Control: no-store`, `nosniff`,
  a deny-all CSP (except the HTML docs), `X-Frame-Options`, `Referrer-Policy`.
- **Load tests** (`loadtests/`, `load` extra):
  - Locust profiles (capacity, and abuse with one flooding client), an
    OpenAI-compatible LLM stand-in, and a results summarizer;
  - a `Load test` workflow runs them against the real image at 0.1 CPU and
    512 MB;
  - results are in `docs/load-testing.md`.
- **CI:** a read-only token for the CI workflow; Dependabot for the Docker
  base image.

### Fixed (Phase 7)

- **On the Render demo, every visitor shared the same rate-limit buckets.**
  Render sits behind Cloudflare, so the last `X-Forwarded-For` hop (which the
  demo used) is one of Render's internal proxies, not the visitor. A live probe
  allowed 6 rapid searches instead of the burst of 3: two internal proxies were
  taking turns. One busy visitor could exhaust the per-client limits, and the
  per-visitor daily share, for everyone. `render.yaml` now keys on
  `CF-Connecting-IP`, which Cloudflare sets and clients can't override.

- **Parser crashes returned 500s instead of 422s.** Deeply nested JSON and CSV
  fields over 128 KiB now fail cleanly.
- **The calculator's `round()` accepted any number of digits.**
  `round(5, -10**9)` made Python compute 10**(10**9) in a thread its timeout
  can't stop. Digits are now bounded to ±100.
- **Secrets showed in `repr(settings)`.** The provider key and operator token
  no longer appear.
- **Embedding batch size: the default is now 8 (was 32).** ONNX Runtime keeps
  the memory its largest batch needed: a runtime ingest at batch 32 added
  229 MB for good, which on the demo's 512 MB instance one upload could
  trigger. At batch 8 it adds 65 MB, at the same speed (`docs/load-testing.md`).
- **The deployment image runs ONNX Runtime with one thread**
  (`SCRAG_EMBEDDING_THREADS=1`, a new setting). On a CPU-quota host, one
  thread per core spent 12.5 ms of CPU per query embedding against 3.2 ms with
  one, for about 1 ms more wall time. In CI, at 0.1 CPU on the same runner, 10
  busy users saw search at 7 / 120 ms median / p95 instead of 990 / 2,300 ms,
  and live answers at 1.0 / 1.2 s instead of 3.1 / 5.7 s.
- **`scripts/smoke.py` re-ingested the corpus of any non-demo server it
  tested.** It now only sends `/ingest` to the demo, to check the call is
  refused. It also gained `--timeout` for cold, slow instances.

### Added (Phase 6: observability and evaluation)

- **Prometheus metrics** at `GET /metrics` (and `/api/v1/metrics`; operator
  only on the demo):
  - HTTP requests and latency by route template;
  - pipeline stage durations, outcomes and attempts;
  - LLM calls, latency and tokens by model and outcome;
  - agent and tool outcomes, cache lookups and job outcomes.
  - Cardinality is bounded: route templates only, unknown tool names collapsed
    to `unknown`.
  - `docker compose --profile observability` runs a local Prometheus.
- **Cost per answer:**
  - `/query` responses carry `usage` (provider-reported LLM calls and tokens,
    by model) and `timings_ms` per stage, and the UI shows them;
  - `estimated_cost_usd` appears only when `SCRAG_LLM_PRICES` is set, never
    guessed;
  - nested usage ledgers forward to their parent.
- **Optional OpenTelemetry tracing** (`otel` extra,
  `SCRAG_OTEL_EXPORTER=console|otlp`):
  - spans for HTTP requests, pipeline stages, LLM calls (GenAI attributes),
    agent runs and tools;
  - off by default, at no cost.
- **Golden set grown from 40 to 60 questions**, covering the weakest
  documents, and re-measured: hybrid k = 5 recall 0.992, hit 1.000, MRR 0.966.
- **`scrag eval --compare N`:** answer quality across a dense baseline,
  hybrid, the self-correcting pipeline and the agent.
  - One independent judge grades each answer, with keyword coverage and an
    abstention rate alongside.
  - Paced to the provider's tokens-per-minute limit.
  - Includes `data/eval/hard.jsonl` (hard and unanswerable questions).
- **ADR 0010** (observability).

### Changed

- **Demo `top_k` is 5 (was 3).** Measured: at k = 3 hybrid retrieval missed 2
  of 60 questions that k = 5 retrieves, and the pipeline then answered them
  correctly. The cost is about 40% more tokens per answer.
- **Measured finding:** on the sample corpus, self-correction never changed an
  outcome, at about 2.6 times the cost of single-shot hybrid answering.
  Retrieval depth was the bottleneck (see `docs/evaluation.md`).


### Added (Phase 5: web UI)

- Web UI pages, all on one shared shell (connection status, live budget,
  navigation):
  - **Ask** (`/`):
    - live pipeline progress;
    - scope selector (sample docs, my documents or both);
    - a conversation thread, with turns saved to the session;
    - a history sidebar to reopen or delete conversations.
  - **My documents** (`/documents/`):
    - a private session showing its expiry, usage and limits;
    - drag-and-drop upload with client-side checks;
    - live ingestion status, per-document delete;
    - two-step "delete all my data".
  - **Agent** (`/agent/`):
    - the trace streamed live;
    - the plan and each tool call's input, status and latency;
    - numbered evidence matching the answer's `[S1]` citations;
    - verification, and token and limit usage.
  - **How it works** (`/about/`): the pipeline, measured retrieval quality,
    free-tier architecture and privacy.
- **Streaming endpoints:** `POST /api/v1/query/stream` and
  `POST /api/v1/agent/run/stream` (Server-Sent Events: `progress`, `result`,
  `error`). The pipeline reports each stage (retrieve, guardrail, generate,
  evaluate per attempt), and the agent reports its trace events as they
  happen. A failing listener never breaks a run.
- **The agent can search a visitor's uploads** (`scope` on `/agent/run`). The
  per-session tool set is read-only: document search and calculator.
- **`DemoInfo.features`:** `sessions`, `agent` and `streaming`, so the UI
  shows only what the server offers.
- **Tests:**
  - backend: progress events, both streaming endpoints (including error
    events, budget refunds and pre-stream HTTP errors) and session-scoped
    agent search;
  - web unit tests on Node's built-in runner (SSE parser, session store,
    history pairing, agent evidence numbering), run in CI.


## [0.3.0] - 2026-11-10

Highlights: a bounded tool-using agent (Phase 3), optional Postgres
persistence with sessions, uploads, history and durable jobs (Phase 4), and the
project's first public deployment on free tiers. The Phase 2 work (hybrid
retrieval and the evaluation harness) is in 0.2.0 below.

### Project (tooling and hardening)

- Security tooling:
  - CodeQL code scanning (Python and TypeScript, weekly and on every PR);
  - a CI `audit` job: `pip-audit` on the deployed dependency set and
    `npm audit` on the web UI;
  - pre-commit hooks (ruff, YAML/TOML/JSON checks, private-key detection,
    whitespace) with an `.editorconfig`;
  - line endings normalized with `.gitattributes`;
  - `CITATION.cff`.
- Web UI:
  - Open Graph and Twitter preview metadata, a canonical URL, and
    `robots.txt`;
  - the Render static site sends immutable caching for hashed assets and
    security headers (CSP, `X-Frame-Options`, `Referrer-Policy`,
    `Permissions-Policy`). The CSP was verified in a browser before
    shipping.

### Project (open-source readiness)

- Community files:
  - `SECURITY.md`, with private vulnerability reporting, scope and rules for
    testing the live demo safely;
  - `CODE_OF_CONDUCT.md` (Contributor Covenant 2.1);
  - issue forms and a PR template;
  - Dependabot for pip, npm and GitHub Actions.
- `CONTRIBUTING.md` rewritten: extras, the Postgres tests, web UI development,
  migrations and free-tier constraints.
- `docker-compose.yml` gains an optional local Postgres (`--profile db`).
- `docs/deployment.md` adds "Deploy your own copy" for forks.
- The planning docs describe the live deployment and no longer read as notes
  for a single owner.


### Added (Phase 4: persistence and identity)

- **Optional Postgres + pgvector persistence** (`SCRAG_DATABASE_URL`, extra
  `postgres`). Without it the API behaves exactly as before.
- **Anonymous sessions** (`POST/GET/DELETE /api/v1/sessions[/me]`):
  - 256-bit tokens stored only as SHA-256 hashes;
  - a fixed TTL (24 h by default); expired sessions are purged with all of
    their data.
- **Uploads** (`POST /api/v1/documents`, plus list, get and delete):
  - TXT/MD/HTML/CSV/JSON/PDF/DOCX;
  - text extracted at upload, with immediate 413/415/422 errors;
  - only the text is stored, never the original bytes;
  - per-session and global quotas;
  - size checked before the multipart body is parsed.
- **Durable job queue** in Postgres:
  - claimed with `FOR UPDATE SKIP LOCKED` and a lease, and completion is
    fenced, so a stale worker can't overwrite a result;
  - exponential-backoff retries, permanent failures and failure hooks;
  - jobs interrupted by a restart resume once their lease expires;
  - the worker never polls an idle queue, so it creates no keep-alive traffic;
  - `GET /api/v1/jobs/{id}`.
- **Search over uploads:**
  - pgvector cosine and Postgres full text, fused with RRF;
  - `scope` on `/query` and `/search`: `samples`, `session` or `all`.
- **Conversation history:**
  - with a session, `/query` saves each turn and returns `conversation_id`;
  - `GET/DELETE /api/v1/conversations[/{id}]`.
- **Persistent daily demo budget.** It survives restarts, which used to reset
  it after every free-tier sleep. It falls back to the in-process budget during
  a database outage.
- **JWT admin auth** (`SCRAG_ADMIN_SUBJECTS` with `SCRAG_AUTH_JWKS_URL` or
  `SCRAG_AUTH_JWT_SECRET`, e.g. Supabase Auth). Algorithms are pinned by
  configuration.
- **`GET /api/v1/admin/stats`** (operator only).
- **Migrations:** plain SQL, every one with a downgrade (ADR 0007), applied on
  first use or with `scrag db status|upgrade|downgrade`.
- **Tests:** 49 new ones (236 in total), including:
  - 24 against a real Postgres with pgvector, as a new CI job;
  - tenant-isolation, restart-survival and job-resume tests.

### Changed

- Sessions and uploads use `/api/v1` only. The older routes keep their
  unversioned aliases.
- `HealthResponse.persistence` reports `disabled`, `unknown`, `ok` or
  `unavailable`. Health still does no I/O.


### Added (Phase 3: agents and tools)

- **Bounded agent workflow** (`POST /api/v1/agent/run`, `scrag agent`):
  - stages: plan, then approve, then execute (parallel), then write, then
    verify, with at most one correction;
  - hard limits on steps (4), LLM calls (6) and wall time (90 s);
  - the full trace and real provider token usage are returned per run;
  - unusable plans fall back to a knowledge-base search.
- **Tool registry** (`GET /api/v1/agent/tools`):
  - typed pydantic input schemas, `safe`/`sensitive` permissions, timeouts and
    audit records;
  - tool failures are recorded, never raised;
  - tools: `document_search`, `calculator` (whitelisted-AST arithmetic, never
    `eval`) and `reindex_documents` (sensitive: needs explicit approval, and is
    disabled on the public demo).
- **Prompt-injection defenses by construction:**
  - the planner never sees retrieved text;
  - evidence reaches the writer inside delimiters, marked untrusted and
    escaped against tag injection;
  - the writer has no tool access.
- **`UsageLedger`.** `OpenAICompatibleClient` records provider-reported tokens
  for every call made inside a tracked context.
- **Demo budget for agent runs.** An agent run costs `SCRAG_AGENT_BUDGET_COST`
  units (default 2). The units are refunded if the run ends awaiting approval
  or fails.

### Fixed

- Demo mode: the read endpoints (`/search`, `/query`, `/agent/run`) stay public
  when an operator token is configured. The token only protects `/ingest`.
  The first live deploy's smoke test caught this.

### Deployment

- Live on Render's free tier:
  - API https://scrag-api.onrender.com;
  - web UI https://scrag-web.onrender.com (a static site in the same Blueprint).
- A GitHub Pages workflow also publishes the UI from `main`.
- Phase 4 is live with a Neon Free Postgres database in Frankfurt
  (`persistence: ok`), verified end to end on the deployment.

## [0.2.0] - 2026-11-10

Phase 2 (retrieval and evaluation) and Phase 2b (deployable demo) build on
Phase 1 (core reliability). The roadmap is in `docs/planning/`.

### Added (Phase 2 / 2b)

- **Hybrid retrieval** is the new default (`SCRAG_RETRIEVAL_MODE`):
  - in-process BM25 (k1 = 1.5, b = 0.75) plus dense search, fused with
    Reciprocal Rank Fusion (k = 60);
  - chunks report `fusion_score` and `keyword_score` alongside the cosine
    `score`;
  - measured on the golden set: MRR 0.915 -> 0.961 and recall@5
    0.950 -> 0.988 (`docs/evaluation.md`).
- **Evaluation harness.** `scrag eval` reports recall@k, hit rate, MRR and
  nDCG, broken down by question type, with optional answer-level evaluation. It
  uses a 40-question golden set (`data/eval/golden.jsonl`) over a sample corpus
  expanded to 16 documents.
- **fastembed (ONNX) embedder.** `SCRAG_EMBEDDING_BACKEND`, `auto` by default.
  It produces the same vectors as sentence-transformers with about half the
  peak memory (211 vs 428 MB measured).
- **Document formats.** HTML, CSV and JSON; PDF and DOCX with the new `docs`
  extra. Files are subject to size and page limits, and unreadable files are
  skipped.
- **Batched guardrail** (`SCRAG_GUARDRAIL_MODE=batch`, the default). Chunks are
  scored in one call instead of one per chunk. It falls back to per-chunk calls
  if the reply is unusable, and makes no further calls if the provider is down.
- **Versioned API** under `/api/v1`; the unversioned paths still work.
- **New endpoints:**
  - `POST /search` runs retrieval only, without an LLM;
  - `GET /demo` returns sample questions, limits and the remaining budget.
- **Demo mode** (`SCRAG_DEMO_MODE`):
  - per-client token-bucket rate limit (`429 rate_limited`, `Retry-After`);
  - global daily budget of live pipeline runs (`429 demo_budget_exhausted`),
    refunded when a run fails;
  - query-length and `top_k` caps;
  - `/ingest` needs the operator token.
- **Answer cache.** Recorded sample answers (`data/demo/samples.json`) and a TTL
  cache for recent live answers. Cached responses are always labelled
  (`cached`, `cached_at`, `cache_source`), and samples are only served while
  the corpus fingerprint matches.
- **`web/`:** a Next.js + Tailwind demo UI as a static export for Vercel. It
  shows sample questions, live vs recorded runs, the attempt timeline,
  per-chunk scores, retrieval-only mode, the remaining budget and a cold-start
  state.
- **Deployment:**
  - the slim Dockerfile has no torch and bakes in the embedding model and
    sample index;
  - `render.yaml` is a Render Blueprint (Free plan);
  - `scripts/smoke.py` and `scripts/record_samples.py`;
  - `docs/deployment.md`;
  - ADRs in `docs/decisions/`.
- **CI:**
  - the container job runs the image under 512 MB / 0.1 CPU, smoke-tests it and
    records peak memory;
  - a web job builds and type-checks the UI.

### Changed (Phase 2 / 2b)

- The Docker image uses fastembed instead of torch. Vectors are identical, so
  existing indexes stay valid.
- The pipeline keeps retrieval order (fused rank in hybrid mode) for
  `used_chunks`.
- `VectorStore` gained `versioned_snapshot()`, which has a default
  implementation.
- Loaders normalize line endings, so documents hash identically on Windows and
  Linux.

Phase 1 (core reliability):

### Changed (breaking)

- **Default LLM model is now `qwen/qwen3.8-27b`.** Groq retired
  `llama-3.1-8b-instant` for free and developer tiers on 2026-08-16, so the old
  default failed on every query. Verified on Groq's free tier on 2026-11-10.
- **`attempts` now counts the attempts executed.** It used to report the number
  of the winning attempt. The new `best_attempt` field holds that, and
  `attempt_history` lists every attempt with its score and explanation.
- **`evaluation_score` may be `null`.** An evaluator outage or unparseable
  evaluator output is no longer reported as a fabricated `0.0`. The new
  `evaluation_status` field is `passed`, `below_threshold`, `unavailable` or
  `skipped`.
- **`guardrail_score` may be `null`.** When a chunk could not be scored it is
  kept (fail-open, as before) but is no longer reported as `1.0`.
- **Error responses use one shape:** `{"error", "detail", "request_id"}`.
  Provider messages and other internal details are no longer returned to
  clients. The blanket `ValueError -> 400` mapping is gone; unexpected errors
  return a generic `500`.
- **New index layout on disk.** Indexes are saved as immutable generations
  under `generations/<id>/`, with a `CURRENT` pointer. Indexes in the old flat
  layout still load.
- **`VectorStore` gained abstract `replace()` and `snapshot()` methods.** Custom
  backends must implement them.
- `max_self_correct_steps` is capped at 10, `top_k` at 100 and
  `guardrail_max_workers` at 32.

### Fixed

- The evaluator's explanation is now passed to the generator on retries.
  Self-correction previously asked for a better answer without saying what was
  wrong.
- If generation fails on a retry, the earlier successful attempt is returned
  instead of the whole request failing.
- Score parsing understands percentages (`85%`), fractions (`8/10`) and
  "N out of M". These used to clamp to `1.0`.
- `/ingest` with `reset=false` no longer duplicates every chunk. It upserts by
  source using a content hash.
- Concurrent `/query` and `/ingest` requests can't observe a partial index.
  Ingestion builds the full index, then swaps it in atomically, and only one
  ingestion runs per process (`409 ingest_in_progress`).
- Multiple API workers sharing an index directory now converge. `/query` reloads
  when another process has saved a newer index generation.
- Embedding dimension mismatches fail fast with an actionable message instead
  of the model's dimension being silently adopted.
- A missing documents directory returns `409 documents_not_found` (CLI: a clear
  message) instead of a `500`. Files that aren't valid UTF-8 are skipped instead
  of aborting ingestion.
- A non-ASCII API token returns `401` instead of crashing with a `500`.
- 7 mypy errors fixed, including a real type error in the LLM client call.

### Added

- `scrag/errors.py`: a domain error hierarchy, each error with a stable code,
  HTTP status and client-safe message.
- An `X-Request-ID` header on every response; the same ID appears in logs.
- `SCRAG_GUARDRAIL_MAX_TOKENS`. Reasoning models such as `openai/gpt-oss-20b`
  return empty output at the default of 8 and need about 256.
- Inline `<think>...</think>` reasoning blocks are stripped from model output.
- `python scripts/verify.py`, a single command for lint, format check, mypy and
  tests. CI now also runs the format and type checks, plus a FAISS backend job.
- Tests grew from 31 to 112.

## [0.1.0] - 2026-07-05

First production-grade release. Reworks the original prototype into a tested,
deployable package with a REST API and CLI over a shared core.

### Added

- Installable `scrag` package (`src/` layout) with `pyproject.toml` packaging,
  `py.typed` marker, and console entry point.
- **FastAPI** service (`/health`, `/query`, `/ingest`) via an app factory with
  lifespan-managed dependencies, plus a **Typer** CLI (`ingest`, `query`,
  `serve`, `info`).
- **Pluggable vector store**: dependency-free NumPy backend (default) and an
  optional FAISS backend, behind a common `VectorStore` interface.
- **Provider-agnostic** OpenAI-compatible LLM client with configurable base URL,
  timeouts, and retries (defaults to Groq).
- Boundary-aware, overlapping **chunker** and batched ingestion.
- Typed, environment-driven configuration (pydantic-settings) and structured
  logging with an optional JSON formatter.
- Optional shared-secret API auth on `/query` and `/ingest` (constant-time
  comparison).
- Test suite (31 tests) that runs offline with fake embedder/LLM, GitHub Actions
  CI across Python 3.10-3.12, `Dockerfile` (non-root) and `docker-compose`.

### Changed

- Self-correction loop now keeps the **best-scoring** attempt instead of the last
  one, so it can never return a worse answer than one already produced.
- Guardrail agent uses a calibrated scoring rubric and scores chunks in parallel;
  relevance/JSON parsing is defensive against malformed model output.
- Index persistence moved to `vectors.npy` + `chunks.jsonl` (no delimiter-based
  truncation).

### Fixed

- Removed an f-string backslash that raised `SyntaxError` on Python < 3.12; the
  package now runs on Python 3.10+.

[Unreleased]: https://github.com/syed-waleed-ahmed/Self-Correcting-RAG/compare/v0.8.3...HEAD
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
