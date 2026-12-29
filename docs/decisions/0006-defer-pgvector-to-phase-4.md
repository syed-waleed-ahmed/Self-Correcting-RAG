# 0006: pgvector comes with the database, not before it

**Status:** Accepted (2026-11-10), implemented in 0.3.0.

**Decision.** pgvector is used only for what lives in Postgres anyway: visitors'
uploads. The sample corpus stays in a file-backed index inside the image.

**Rationale.**
- The core demo deliberately needs no database (ADR 0002).
- A vector store in Postgres needs a schema, migrations and connection management.
  Sessions and uploads bring those along; for the sample corpus alone they would be
  plumbing without a use.
- The file-backed stores handle the sample corpus correctly, including atomic swaps
  and cross-process refresh.

**Consequences.**
- Uploads are shared by every host that uses the same database. The sample index is
  the same on every host because it is part of the image (risk R23).
