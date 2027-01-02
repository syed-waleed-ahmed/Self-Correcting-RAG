# 0007: Migrations are plain SQL files

- **Status:** accepted
- **Date:** 2026-11-10

## Context

SCRAG has no object-relational mapper: every query is written in SQL. Alembic, the usual tool for migrations,
would add SQLAlchemy to an image that has to run in 512 MB. Every migration also needs a way back.

## Decision

- A migration is a pair of files, `NNNN_name.up.sql` and `NNNN_name.down.sql`, in
  `src/scrag/persistence/sql/`. Loading fails if one of them is missing.
- All pending migrations run in one transaction under an advisory lock, so several processes can start at the
  same time. The lock belongs to the transaction and therefore also works through a connection pooler.
- The API migrates when it first uses the database. `scrag db status`, `upgrade` and `downgrade` do it by
  hand.

## Consequences

- Changes to the schema are written by hand, which is fine for a few tables.
- If a migration fails, nothing of it remains. The API keeps answering questions about the sample documents.
- CI applies all migrations, reverts them and applies them again.
