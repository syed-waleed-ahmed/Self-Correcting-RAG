# 0008: One optional PostgreSQL database, anonymous sessions and no idle traffic

- **Status:** accepted
- **Date:** 2026-11-10

## Context

Sessions, uploads, history, background jobs and daily limits have to survive a restart. They should run on a
free database, next to an API that sleeps when nobody visits.

| Checked on 2026-11-10 | Neon Free | Supabase Free |
| --- | --- | --- |
| Without use | Sleeps after 5 minutes and wakes with the next connection | Pauses after 7 days until someone resumes it |
| Storage | 1 GB for each project | 500 MB for each database |
| Over the limit | Writes fail, nothing is billed | The database becomes read-only |

## Decision

**Provider.** The demo uses Neon, because a demo can be idle for weeks and Neon wakes by itself. Any
PostgreSQL with the `vector` extension works.

**Availability.** The database is optional and is not needed to start the API. The first use connects and
migrates. If the database is down, calls fail at once for 30 seconds instead of waiting, and questions about
the sample documents still work. A deadlock is not an outage: the transaction is repeated.

**No idle traffic.** The job worker sleeps while its queue is empty, and `/health` doesn't ask the database.
Without visitors, the database gets no queries and can sleep.

**Isolation.** Every row of a visitor belongs to a session, and every query filters by it. Another session's
data is reported as not found. The tables are in a schema of their own, with row-level security on.

**Sessions.** They are anonymous. A token has 256 random bits, and only its hash is stored. A session ends 24
hours after it was created, and its data is deleted.

**Uploads.** Only the extracted text is stored, never the file. Extraction happens during the upload, so a
bad file fails at once. Splitting and embedding run as a job. Limits apply to each session, to each visitor
in a day and to the whole database.

**Jobs.** They are rows in the database, claimed with `FOR UPDATE SKIP LOCKED` and a lease that is extended
while the job runs. If a process dies, another one takes over after the lease. A job can run more than once,
so each one replaces its earlier result.

**Search in uploads.**

- Vectors are compared one by one, not through an index. A session has a few hundred passages at most, and an
  approximate index could return too few of them after filtering by session.
- Keywords use the full-text search of PostgreSQL. It stores `config.py` or `0.7.6` as one word, so such
  identifiers are also searched as text.
- A row records its embedding model, and only vectors of the current model are compared.

**Daily limits.** They are counted in the database, because counters in memory would start again whenever the
API wakes up.

## Consequences

- A visitor who loses the token loses access to the session.
- A document whose job fails at every attempt is marked `failed`, with a reason.
- Text without spaces between words, such as Chinese, is found in uploads mainly by its meaning, because
  PostgreSQL doesn't split it into words.
