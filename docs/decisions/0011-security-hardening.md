# 0011: Narrow read-only tools, layered limits and measured protections

- **Status:** accepted
- **Date:** 2026-11-10

## Context

The demo is public and anonymous and runs with few resources. Visitors steer its agent, so whatever the
planner sends to a tool has to be treated as a visitor's input. Tools for SQL and for web pages are useful,
and they are also common ways into a network or a database. Files from visitors can be built to exhaust a
parser. The [threat model](../threat-model.md) has the full analysis.

## Decision

**Tools are limited by their construction, not by a prompt.**

- `sql_query` runs on a private copy of the public document list in SQLite. It allows only `SELECT`, has a
  time limit and can't reach the application's database.
- `web_fetch` is off until an operator allows hosts. It fetches only text over HTTPS from public addresses,
  connects to the address it has checked and checks every redirect.
- The planner never sees retrieved text or the output of a tool, so neither can choose the next tool.

**Uploads are checked before a parser reads them:** the size, whether the content matches the file type, and
for DOCX the size and the number of unpacked parts. Any failure of a parser is reported as a bad file, not as
a server error.

**Limits are layered,** each for a different resource:

| Limit | Protects |
| --- | --- |
| Requests of one visitor, for all endpoints | CPU and database |
| Requests of one visitor to expensive endpoints | The provider's limit for a minute |
| Live runs of one visitor in a day | Fairness between visitors |
| Live runs of all visitors in a day | The provider's limit for a day |
| Sessions and documents | Storage |
| Size of a request | Memory |

**Protections are measured.** A load test runs the real image with the free plan's CPU and memory
([load testing](../load-testing.md)).

## Consequences

- Every control has a test, and the threat model names what remains.
- No extra service is needed, neither Redis nor a web application firewall.
- A flood that is refused still slows other visitors, because one process handles every request. Protection
  against large attacks belongs in front of the API.
- The SQL tool knows the sample documents, not a visitor's uploads.
