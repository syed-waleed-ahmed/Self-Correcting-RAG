# Threat model

This page lists what could go wrong with SCRAG, what protects against it and what remains. It covers the API,
the command line, the database, the web UI, the public demo, and the repository with its CI.

It follows STRIDE at each trust boundary. Every control named here exists in the code and has a test. Last
reviewed for version 0.8.3, on 2026-12-29. Report anything it misses in private, as described in the
[security policy](../SECURITY.md).

- [System](#system)
- [Threats and controls](#threats-and-controls)
- [Out of scope](#out-of-scope)
- [Keeping this page current](#keeping-this-page-current)

## System

```mermaid
flowchart LR
    V[Visitor's browser<br/>untrusted] -- "TB1: HTTPS, CORS" --> E[Proxy of the host]
    E --> API[SCRAG API<br/>one process]
    API -- "TB2: prompts, API key" --> LLM[Model provider<br/>third party]
    API -- "TB3: TLS, own schema" --> DB[(PostgreSQL)]
    D[Documents<br/>untrusted text] -. "TB4: data, never instructions" .-> API
    API -- "TB5: tool calls" --> T[Tools: search, calculator,<br/>read-only SQL, web pages]
    T -- "TB6: allowed hosts, HTTPS" --> W[External pages<br/>untrusted]
    R[Repository and CI] -- "TB7: build and deploy" --> API
```

| Boundary | What crosses it | Main concern |
| --- | --- | --- |
| TB1 | Requests from the internet | Abuse of a free service, access to other visitors' data |
| TB2 | Questions and passages, the provider's key | Use of the quota, privacy |
| TB3 | Sessions, uploads, history, jobs, counters | Access across sessions, injection, storage |
| TB4 | Text of documents into prompts | Prompt injection |
| TB5 | Tools and inputs chosen by a model | Visitors steer the model, so a tool must be safe for any input |
| TB6 | Addresses to fetch and their content | Requests into internal networks, hostile replies |
| TB7 | Code, dependencies, workflows | Supply chain, leaked secrets |

### What is protected

- The provider's key and its daily quota
- The operator's token and the rights of administrators
- Visitors' uploads, questions, history and session tokens
- The capacity of a small free host and database
- The repository, because `main` deploys by itself

### Who acts

- **Visitors** are anonymous and untrusted. They can call every public endpoint and steer the planner through
  their task. On a private server, only `/health`, `/demo` and the API documentation are public.
- **Authors of documents** can place text in an upload or a web page, and so in a prompt.
- **Models** are untrusted too: their output is checked before code or tools use it.
- **The operator** holds the token and can ingest, read metrics and see statistics.
- **Authors of dependencies** run code in CI and in the image.

## Threats and controls

### Spoofing

| ID | Threat | Controls | What remains |
| --- | --- | --- | --- |
| S1 | Someone acts as the operator | The token is compared in constant time. The algorithms for a JWT come from the configuration, and `exp`, `sub` and `aud` are required. On the demo, operator endpoints refuse everyone else. Tests: `test_auth.py`, `test_observability.py` | A leaked token has to be replaced |
| S2 | Someone guesses or steals a session token | 256 random bits, stored only as a hash, sent in a header and never in an address, valid for 24 hours. Tests: `test_persistence.py` | A token copied from the visitor's own device |
| S3 | Someone fakes an address to escape the limits | The address comes from a header that the host's proxy sets, or from a fixed position in `X-Forwarded-For`. IPv6 is counted by /64 network. Tests: `test_security.py` | Attackers with many real addresses (D1, D2) |
| S4 | Someone uses a private server without its credential | Every endpoint asks for it before any work is done. A test calls all of them and compares the open ones with a short list, so a new endpoint can't be open by accident. Tests: `test_auth.py` | `/health` and `/demo` show the version, the models and the sample questions. The rate limits belong to demo mode, so a private server on the internet needs a proxy with limits |

### Tampering and elevation of privilege

| ID | Threat | Controls | What remains |
| --- | --- | --- | --- |
| T1 | A visitor reads or changes another session's data | Every row belongs to a session, and every query filters by it. Another session's data is reported as not found. Row-level security is on. Tests: `test_persistence.py` | None known |
| T2 | SQL injection into the database | All values are parameters. Only constants of the code are part of a statement | None known |
| T3 | A document makes the agent use a tool | The planner sees only the task, never documents or the output of tools. The writer has no tools. Sensitive tools need an approval, on the demo by the operator. If the plan changes after an approval, the web UI asks again. Tests: `test_orchestration.py` | None known for tools. For the text of answers, see T7 |
| T4 | The planner sends hostile SQL | The tool works on a private copy of public data. Only `SELECT` on two tables and a list of pure functions is allowed, for one second and with limits on rows and values. Tests: `test_agent_tools.py` | About one second of CPU for each call |
| T5 | The planner fetches an internal address | Off until the operator allows hosts. Then HTTPS on port 443 only, public addresses only, a connection to the address that was checked, a new check for each redirect, and text only, with limits on size and time. Tests: `test_agent_tools.py` | An allowed host can serve misleading text |
| T6 | The calculator runs code | It evaluates a parsed expression with a list of allowed operations, never `eval`. Exponents, digits and results are limited. Tests: `test_orchestration.py`, `test_security.py` | None known |
| T7 | A document changes the answer, passes the guardrail or gets a wrong answer a good grade | Questions, answers and documents reach each model inside tags that their text can't close, marked as data. Another model checks the answer and names its passages, and code computes the score. A model can start at most one more search, in the visitor's own scope. Readers see the passages. Tests: `test_prompting.py`, `test_evaluator.py`, `test_corrective_search.py` | No prompt stops every injection. A document can also be wrong: the grade says that documents support an answer, not that it is true |

### Repudiation

| ID | Threat | Controls | What remains |
| --- | --- | --- | --- |
| R1 | Abuse can't be traced | Every response and log line has a request ID. Tool calls leave a record, and refusals are counted in the metrics | Visitors are anonymous by design, and no addresses are stored |

### Information disclosure

| ID | Threat | Controls | What remains |
| --- | --- | --- | --- |
| I1 | Errors reveal paths, replies of the provider or code | Clients get a stable code, a safe message and a request ID. Details stay in the log. Tests: `test_api_errors.py`, `test_streaming.py` | None known |
| I2 | Secrets appear in logs | Keys exist only in the environment and are left out when settings are printed. Tests: `test_security.py` | A secret that future code writes to a log |
| I3 | A cache keeps tokens or data | Responses are sent with `Cache-Control: no-store`, `nosniff`, a strict content policy and no referrer. Tests: `test_security.py` | None known |
| I4 | The model provider sees questions and uploads | The web UI and the README say so. Only the passages that were found are sent | Accepted and disclosed |

### Denial of service

| ID | Threat | Controls | What remains |
| --- | --- | --- | --- |
| D1 | The daily quota is used up | Limits for each visitor in a minute and in a day, and one for all visitors in a day. With a database they survive a restart; an address is stored only as a keyed hash and deleted after a day. Recorded answers need no quota, and fallback models take over. Tests: `test_demo.py`, `test_security.py`, `test_persistence.py` | Many real addresses can use up the day. Sample questions still work |
| D2 | A flood of requests exhausts the process or the database | A limit for each visitor on all requests, checked before anything else. In a [load test](load-testing.md), a flooding client got at most 0.15% of its requests served and no visitor's request failed. Tests: `test_security.py` | Searches of other visitors take three to four times as long during a flood. Large attacks need protection in front of the API |
| D3 | Huge requests fill the memory | A request may have 64 KiB, and an upload its own limit. Bodies without a stated length are counted while they arrive. Tests: `test_security.py`, `test_workspace.py` | None known |
| D4 | Files built to exhaust a parser | The content must match the file type. For DOCX, the unpacked size, the number of parts and their ratio are checked first, and its XML is read as a stream with limits. PDF files may have 50 pages and take 30 seconds. Extracted text is measured while it grows. Tests: `test_loader_limits.py`, `test_security.py` | A single PDF page can take long, because time is checked between pages |
| D5 | The free database fills up | Limits on documents and passages for each session, on sessions and uploads for each visitor in a day, and on all documents and sessions. Data is deleted after 24 hours. Tests: `test_persistence.py` | Many real addresses can reach the overall limits |
| D6 | Expensive input for a tool | The limits of T4, T5 and T6, and a timeout for every tool | A thread that timed out runs until the tool's own limit ends it |
| D7 | Slow or abandoned runs | A run has a time limit and makes at most 7 model calls. It stops before the next call when the client leaves. Waiting streams don't occupy a thread. Tests: `test_streaming.py`, `test_corrective_search.py`, `test_llm_client.py` | A model call that has started is used up |

### Supply chain

| ID | Threat | Controls | What remains |
| --- | --- | --- | --- |
| C1 | A dependency with a known vulnerability | `pip-audit` of the deployed packages and `npm audit` in CI, updates from Dependabot, and CodeQL | A vulnerability without a fix |
| C2 | A compromised workflow or action | The CI token can only read. Actions are pinned to a commit, which the repository's settings enforce. `main` accepts only pull requests that pass the checks | A pinned version that is itself compromised |
| C3 | A secret in a commit | GitHub scans for secrets and refuses the push. `.env` is ignored by git | A secret in a format that GitHub doesn't know |

**Accepted advisory.** CI ignores `GHSA-rr9w-vmjp-9cg9` (CVE-2026-137940), a crash in `PIL.ImageMath` of Pillow
13.0.0 and earlier without a published fix. Pillow is a dependency of fastembed, and SCRAG never calls that
module. The exception will be removed when there is a fixed version.

## Out of scope

- Attacks that are larger than one small free instance can absorb
- Vulnerabilities in Groq, Render, Neon or GitHub
- A compromised account of a maintainer

## Keeping this page current

Update it in the same pull request as any change that adds an endpoint, a tool, an external call or a new kind
of stored data.
