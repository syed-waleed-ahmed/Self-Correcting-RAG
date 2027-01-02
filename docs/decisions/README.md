# Architecture decision records

Each record explains one decision that shapes SCRAG: what led to it, what was decided and what follows from
it. A record describes the decision as it stands today. The [changelog](../../CHANGELOG.md) has the history.

| Record | Decision | Since |
| --- | --- | --- |
| [0001](0001-fastembed-deployment-embedder.md) | fastembed runs the embedding model in deployment | 0.2.0 |
| [0002](0002-bundled-index-and-recorded-samples.md) | The image contains the sample index and recorded answers | 0.2.0 |
| [0003](0003-hybrid-retrieval-default.md) | Hybrid search is the default | 0.2.0 |
| [0004](0004-groq-only-public-demo.md) | The public demo uses Groq only | 0.2.0 |
| [0005](0005-in-process-demo-limits.md) | Demo limits live in the process or in PostgreSQL, without Redis | 0.2.0 |
| [0006](0006-pgvector-with-the-database.md) | pgvector is used for uploads only | 0.3.0 |
| [0007](0007-plain-sql-migrations.md) | Migrations are plain SQL files | 0.3.0 |
| [0008](0008-postgres-persistence-design.md) | One optional PostgreSQL database, anonymous sessions and no idle traffic | 0.3.0 |
| [0009](0009-sse-stage-streaming.md) | Streams report stages, not the words of an answer | 0.4.0 |
| [0010](0010-observability.md) | Prometheus metrics, optional tracing and the cost of each answer | 0.4.0 |
| [0011](0011-security-hardening.md) | Narrow read-only tools, layered limits and measured protections | 0.4.0 |
| [0012](0012-bounded-agent-workflow.md) | Agents run in a bounded workflow of our own | 0.3.0 |
| [0013](0013-corrective-retrieval.md) | A correction improves the evidence before the wording | 0.8.0 |
| [0014](0014-claim-level-evaluation.md) | The evaluator lists claims, and code computes the score | 0.8.0 |
| [0015](0015-stopping-a-run.md) | A run ends with its time limit or with its reader | 0.8.0 |

## Adding a record

Copy the structure of an existing record: status, context, decision, consequences. Give it the next number,
add it to the table and name the evidence for the decision. If a decision changes, update its record and
note the change in the changelog.
