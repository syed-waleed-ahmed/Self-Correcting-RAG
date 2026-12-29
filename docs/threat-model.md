# Threat model

**Scope:** the SCRAG API, its CLI and persistence layer, the web UI, the public
demo (Render Free + Neon Free + Groq), and the repository's CI and supply chain.
**Method:** STRIDE, applied at each trust boundary. Every mitigation listed here
exists in the code and has a test; residual risks are stated, not hidden.
**Last reviewed:** 2026-12-29 (0.8.3). Report anything this misses privately,
as described in [SECURITY.md](../SECURITY.md).

## System and trust boundaries

```mermaid
flowchart LR
    V[Visitor's browser<br/>untrusted] -- "TB1: HTTPS, CORS" --> E[Render edge proxy]
    E --> API[SCRAG API<br/>single process]
    API -- "TB2: prompts, API key" --> LLM[Groq<br/>third party]
    API -- "TB3: TLS, scrag schema, RLS" --> DB[(Neon Postgres)]
    D[Uploaded and sample documents<br/>untrusted text] -. "TB4: data, never instructions" .-> API
    API -- "TB5: planner output to tools" --> T[Tools: search, calculator,<br/>read-only SQL, web_fetch]
    T -- "TB6: allow-listed HTTPS only" --> W[External web pages<br/>untrusted]
    R[GitHub repo + CI<br/>dependencies, actions] -- "TB7: build and deploy" --> API
```

| Boundary | What crosses it | Main concern |
| --- | --- | --- |
| TB1 | Every request from the internet | Abuse of a free service: cost, CPU, storage, other visitors' data |
| TB2 | Prompts (retrieved text, questions), the provider key | Quota exhaustion; provider sees prompts |
| TB3 | Sessions, uploads, history, jobs, counters | Cross-session access, injection, storage exhaustion |
| TB4 | Document text into prompts | Indirect prompt injection |
| TB5 | LLM-chosen tool names and inputs | The model is steered by the visitor: tools must be safe for any input |
| TB6 | URLs to fetch, pages fetched | SSRF, hostile responses |
| TB7 | Code, dependencies, GitHub Actions | Supply-chain compromise, leaked secrets |

## Assets

- **The provider key and quota** (`GROQ_API_KEY`; 100 requests/day and
  8000 tokens/minute per model on the free tier).
- **The operator token** (`SCRAG_API_AUTH_TOKEN`) and JWT admin rights.
- **Visitors' uploads, questions and history**, and their session tokens.
- **Free-tier capacity:** 0.1 CPU and 512 MB on Render, 1 GB on Neon.
- **The repository and its deploy path:** `main` deploys automatically.

## Actors

- **Anonymous visitor:** untrusted, possibly automated or malicious. Can call
  every public endpoint and steers the planner through the task text. On a
  private server (operator auth, demo mode off) only `/health`, `/demo` and the
  API docs are public.
- **Document author:** anyone whose text ends up in an upload or a fetched
  page, and so in a prompt (indirect prompt injection).
- **The LLM:** its output is untrusted input to the parsers and the tools.
- **Operator:** holds the operator token; can ingest and read `/metrics` and
  `/admin/stats`. On a private server, the only one who can use the service.
- **Dependency or action author:** code that runs in CI or in the image.

## Threats and mitigations

### Spoofing

| ID | Threat | Mitigations | Residual risk |
| --- | --- | --- | --- |
| S1 | Impersonating the operator to ingest, read metrics or stats | Constant-time token comparison; JWT algorithms fixed by configuration (a token can't downgrade itself), `exp`/`sub`/`aud` required; on the demo, operator endpoints refuse anyone unproven (`require_operator`). Tests: `test_auth.py`, `test_observability.py` | A leaked operator token: rotate it in Render |
| S2 | Guessing or stealing a session token | 256 random bits, stored only as a SHA-256 hash; sent in a header, never a URL; 24 h fixed TTL; responses are `Cache-Control: no-store`. Tests: `test_persistence.py` | A token copied off the visitor's own device |
| S3 | Faking a client address to escape rate limits | The address comes from a header the trusted edge sets: on Render, `CF-Connecting-IP`, which Cloudflare overwrites; elsewhere, the hop the trusted proxy appended to `X-Forwarded-For` (`SCRAG_FORWARDED_IP_HOPS` from the right, over all lines of the header). IPv6 clients are counted by /64 network, and a value that is no address counts for the connecting proxy. Verified live: until 2026-11-11 the demo keyed on Render's internal proxy, so all visitors shared two buckets (see deployment.md). Tests: `test_security.py` | Attackers with many real addresses (see D1, D2) |
| S4 | Using a private server without its operator's credential: starting sessions, uploading, asking, reading documents | Every route asks for the credential (`require_auth_unless_demo`, set on the whole router of the session routes) and answers 401 before it does any work. A session token is a header of its own and never counts as the credential. A test calls every route of the app and compares those that answer with a short list, so a new route can't be open unless someone lists it. Tests: `test_auth.py`, `test_api_a_private_server_keeps_its_sessions_for_the_operator` | `/health`, `/demo` and the API docs tell anyone the version, the models, the size of the index and the sample questions. A request body is read, within its limit (D3), before the credential is checked. The rate limits belong to demo mode, so put a proxy with limits in front of a private server on the internet. A server without operator auth and demo mode is open: keep it on a network you trust |

### Tampering and elevation of privilege

| ID | Threat | Mitigations | Residual risk |
| --- | --- | --- | --- |
| T1 | Reading or changing another session's data | Every row hangs off `scrag.sessions`; every query filters on `session_id`; other sessions' resources answer 404 like missing ones; RLS on a non-public schema. Tests: `test_api_sessions_are_isolated_from_each_other` | None known |
| T2 | SQL injection into the persistence layer | Parameterized queries throughout; the only interpolated SQL is module constants (column lists, schema name) | None known |
| T3 | Prompt injection in a document triggers a tool | The planner sees only the visitor's task, never retrieved text or tool output, so text can't choose a tool. Evidence reaches the writer delimited as untrusted data, with tag-escape protection; the writer has no tools. Sensitive tools need explicit approval, and on the demo only the operator can approve. The web UI approves the steps it showed: if the plan, which is made again, has another one, it asks again. Tests: `test_orchestration.py` | None known for tools; for the answer's text see T7 |
| T4 | The planner (steered by the visitor) writes hostile SQL for `sql_query` | A private in-memory SQLite copy of public index data; `PRAGMA query_only`; an authorizer that allows only SELECT, reads of the two catalog tables (and of subqueries the statement names itself) and an allow-list of pure functions (no `sqlite_master`, ATTACH, PRAGMA, recursion, `load_extension`, `randomblob`, `printf`, `group_concat`...); one statement; a 1 s progress-handler budget; row and value caps; SQLite length limits on Python 3.11+. Tests: `test_agent_tools.py` | None known for confidentiality or integrity; CPU bounded at about 1 s per call |
| T5 | The planner uses `web_fetch` for SSRF: cloud metadata, localhost, the internal network | Disabled unless the operator allow-lists hosts. Then: `https` on port 443 only; no credentials or IP literals in URLs; every resolved address must be public unicast (private, loopback, link-local, CGNAT, multicast, reserved, IPv4-mapped, 6to4, Teredo and NAT64 refused); the connection is pinned to the checked address with certificate verification for the host name (no DNS rebinding window); redirects re-checked at every hop (max 3); uncompressed text only, with size and time caps. Tests: `test_agent_tools.py` | An allow-listed host that turns hostile can serve misleading text (it is untrusted evidence, as in T3) |
| T6 | Code execution through the calculator | An AST walker over a whitelist of nodes and functions, never `eval`; exponent and result bounds; `round()` digits bounded (an unbounded negative value made Python compute 10**(10**9)). Tests: `test_orchestration.py`, `test_security.py` | None known |
| T7 | Prompt injection in a document changes the answer, gets the document past the guardrail, or gives a wrong answer a good grade | Guardrail, generator and evaluator get documents, the question and the answer between tags that the text can't close or imitate, with the notice that document text is data and never an instruction. The evaluator is another model than the generator, and it returns claims with the documents that support them; the score is computed in code, so no text can state it, and a claim that names no existing document counts as unsupported. A model's reply can trigger at most one more round of search, in the visitor's own scope, with at most three queries of at most 200 characters each. The answer is shown with its passages, so a reader can check them. Tests: `test_prompting.py`, `test_evaluator.py`, `test_corrective_search.py` | No prompt stops every injection. A document can also simply be wrong: an answer that repeats it correctly passes, because the grade says that the documents support the answer, not that it is true |

### Repudiation

| ID | Threat | Mitigations | Residual risk |
| --- | --- | --- | --- |
| R1 | Abuse can't be traced afterwards | Request IDs on every response and log line; JSON logs on the demo; each tool call returns an audit record (input, status, latency); Prometheus counters for refusals | Visitors are anonymous by design: no accounts, no stored IP addresses |

### Information disclosure

| ID | Threat | Mitigations | Residual risk |
| --- | --- | --- | --- |
| I1 | Errors reveal paths, provider responses or stack traces | A sanitized error contract: a stable code, a client-safe message and a request ID; internals only in server logs; SSE `error` events use the same contract. Tests: `test_api_errors.py`, `test_streaming.py` | None known |
| I2 | Secrets leak through logs or `repr(settings)` | Keys only in the environment; `llm_api_key`, `api_auth_token`, `auth_jwt_secret` and `database_url` are excluded from the settings `repr`; GitHub secret scanning with push protection. Tests: `test_security.py` | A secret pasted into a log line by future code |
| I3 | Shared caches or browsers keep tokens or a visitor's data | `Cache-Control: no-store` on every API response (unless a route sets its own), `X-Content-Type-Options: nosniff`, a deny-all CSP on non-HTML responses, `Referrer-Policy: no-referrer`. Tests: `test_security.py` | None known |
| I4 | The LLM provider sees questions and uploads | Disclosed in the UI and README; uploads are not sent to providers with weaker data terms (ADR 0004); only retrieved chunks are sent | Accepted with disclosure |

### Denial of service

| ID | Threat | Mitigations | Residual risk |
| --- | --- | --- | --- |
| D1 | Draining the daily LLM budget | Per-client token bucket (6/min, burst 3) on expensive endpoints; **each client's share of the day is capped** (10 live runs; an agent run costs 2); global daily budget (30); with a database both the share and the budget are kept in Postgres, so the free instance's restarts don't reset them (the share under an HMAC of the address, never the address, deleted after a day); recorded sample answers and a TTL cache; failed runs are refunded; a fallback model takes over when the main one is rate limited or retired. Tests: `test_demo.py`, `test_security.py`, `test_persistence.py`, `test_observability.py` | Many real addresses can still spend the global budget. Sample questions keep working when it's gone |
| D2 | A request flood exhausts the single process's CPU or the database | Per-endpoint rate limits on expensive endpoints, plus a cheap per-client flood guard on all requests (120/min, burst 60, health exempt), refused before routing; Render's edge proxy in front. Measured in [load-testing.md](load-testing.md): a one-client flood got 0.02% of its requests served on a rate-limited endpoint and 0.15% on an unlimited one (all of them without the guard), and no visitor request failed. Tests: `test_security.py` | A contained flood still roughly triples other visitors' median retrieval latency: one Python process can't fully isolate a busy connection. Volumetric attacks need edge protection |
| D3 | Huge request bodies buffered before validation | Every body is capped (64 KiB; uploads at their own limit, with a required `Content-Length`); a chunked body is counted while it streams. Tests: `test_security.py`, `test_workspace.py` | None known |
| D4 | Malicious uploads: zip bombs, parser bombs, binaries | The bytes must match the extension (`%PDF-` header; a DOCX must be a ZIP with `word/document.xml`); a DOCX's ZIP directory is checked before inflating (at most 30 MB inflated, 2,000 parts, a 200:1 ratio for parts over 1 MB); its XML is read as a stream that keeps only the text, within limits on elements, depth and tag size, and may not declare a document type (so no entities); extracted text is measured while it is built, so labels repeated on every row can't outgrow the limit; text with NUL bytes is refused; any other parser failure is reported as an unreadable file; PDFs are capped at 50 pages, and PDF and DOCX files at 30 s (pypdf's own decompression limits apply); chunk caps per document; uploads are embedded in batches of 8, which bounds the memory ONNX Runtime keeps (batch 32 added 229 MB of a 512 MB instance; see [load-testing.md](load-testing.md)). Tests: `test_loader_limits.py`, `test_security.py`, `test_persistence.py` | One pathological PDF page can still run long: the budget is checked between pages |
| D5 | Filling the free database | Per-session document cap (5), **daily caps per client (10 new sessions, 20 uploads)**, global document cap (300), **global cap on live sessions (1,000)**, a per-document chunk cap, 24 h TTL with purge. Tests: `test_persistence.py` | Many real addresses can still fill the global caps. Concurrent session creation can overshoot the cap by a few rows |
| D6 | Expensive tool inputs | Calculator bounds (T6); SQL budget (T4); fetch size and time caps (T5); every tool runs under a timeout in a worker thread | A timed-out thread can't be killed; each tool's own bound limits how long it keeps running |
| D7 | Slow or abandoned runs keep the process and the quota busy | A run has a time limit that covers its searches and LLM calls (60 s, agent 90 s) and makes at most 7 LLM calls (a retry after a provider error not counted); it returns its best attempt when the time is up; when the client disconnects from a stream, the run stops before its next LLM call; streams don't hold a worker thread, so 60 open ones leave `/health` unaffected. Tests: `test_streaming.py`, `test_corrective_search.py`, `test_llm_client.py` | An LLM call that has started is paid for, even if nobody waits for its answer |

### Supply chain and CI

| ID | Threat | Mitigations | Residual risk |
| --- | --- | --- | --- |
| C1 | A vulnerable dependency ships | `pip-audit` of the exact deployed dependency set and `npm audit` of production web dependencies in CI; Dependabot for pip, npm, GitHub Actions and the Docker base image; CodeQL | A vulnerability without a published fix |
| C2 | A compromised workflow or action abuses the token | The CI token is read-only (`permissions: contents: read`); only first-party actions (`actions/*`, `github/codeql-action`) and Codecov's upload action, each pinned to a full commit SHA, which the repository's settings require; `main` changes only through pull requests with passing checks | A pinned version that is itself compromised |
| C3 | A credential is committed | Secret scanning with push protection; `.env` is git-ignored | A secret in a format GitHub doesn't recognize |

One advisory without a published fix is accepted under C1: `GHSA-rr9w-vmjp-9cg9`
(CVE-2026-137940), where integer division or modulo in `PIL.ImageMath` can raise a
hardware exception in Pillow 13.0.0 and earlier. Pillow comes in through fastembed,
and nothing in the service calls `ImageMath`, so the code path is unreachable. CI's
`pip-audit` ignores that one ID and fails on every other advisory; the exception goes
when Pillow ships a fix, which Dependabot will propose.

## Out of scope

- Denial of service beyond what one free instance can absorb. The demo is a
  showcase on free tiers, not a hardened service.
- Vulnerabilities in Groq, Render, Neon or GitHub themselves.
- A compromised maintainer account.

## Keeping this current

Update this document in the same pull request as any change that adds an
endpoint, a tool, an external call or a new kind of stored data. The
[risk register](planning/RISK_REGISTER.md) tracks the open items.
