# CLAUDE.md

Guidance for AI coding agents working in this repository. Read the doc for the area you touch:
[README](README.md), [CONTRIBUTING](CONTRIBUTING.md), [decisions](docs/decisions/README.md),
[evaluation](docs/evaluation.md), [deployment](docs/deployment.md), [threat model](docs/threat-model.md).

## What this is

SCRAG (package `scrag`, repo "Self-Correcting RAG"): a multi-agent RAG pipeline that retrieves, guardrails,
generates, then evaluates and corrects its own answer. Python 3.10+ with FastAPI, a Typer CLI (`scrag`), hybrid
retrieval (BM25 + dense, fused with RRF), optional Postgres/pgvector persistence, and a Next.js static-export UI in
`web/`. It ships as a Docker image on Render Free plus a static site (live demo in the README); all on free tiers.

## Environment

Python 3.12 virtualenv in `.venv/`, made with uv:

    uv venv --seed --python 3.12 .venv
    uv pip install --python .venv/Scripts/python.exe -e ".[dev,docs,onnx]"

(`onnx` gives real embeddings through fastembed without torch, as in the Docker image; `local` would add
sentence-transformers and torch, `faiss` the FAISS backend.) Run tools through the venv, not a global Python.

The UI in `web/` needs Node 22 and `npm ci` (lockfile: `web/package-lock.json`; there is no `.nvmrc`).

## Commands

```bash
.venv/Scripts/python -m pytest                        # whole suite (offline: fakes, no key, no network)
.venv/Scripts/python -m pytest tests/test_pipeline.py -k "name"   # single file or test
.venv/Scripts/python -m ruff check .                  # lint
.venv/Scripts/python -m ruff format --check .         # format check (drop --check to apply)
.venv/Scripts/python -m mypy src scripts loadtests    # type check
.venv/Scripts/python scripts/verify.py                # all four in CI order; --fix applies ruff first
.venv/Scripts/scrag ingest                            # build the index from data/docs
.venv/Scripts/scrag serve                             # API on :8000, docs at /docs (also: query agent eval info db)
```

Web, from `web/`: `npm run dev`, `npm run build` (static export to `out/`), `npm run lint` (`tsc --noEmit`),
`npm test`. Point the UI at a local API with `NEXT_PUBLIC_API_BASE_URL=http://localhost:8000 npm run dev`.

CI (`.github/workflows/ci.yml`) enforces, on Python 3.10, 3.11 and 3.12: ruff check, ruff format --check, mypy and
pytest with coverage. It also runs a FAISS job, a Postgres job (full suite plus a `scrag db` downgrade/upgrade round
trip), a Docker `container` job (512 MB, 0.1 CPU; fails above 450 MB peak), web build, lint and tests on Node 22,
`pip-audit`, `npm audit --omit=dev --audit-level=high`, and CodeQL. Run `scripts/verify.py` before a PR.

## Architecture in brief

- Entry points: `src/scrag/cli.py` (Typer; `main.py` is a shim that adds `src/` to the path) and
  `scrag.api.app:create_app` (FastAPI factory). Routes live under `/api/v1`: `api/routes.py` (ops, search, query,
  agent), `api/workspace.py` (sessions, uploads, jobs, history), `api/streaming.py` (SSE per stage, ADR 0009).
- `src/scrag/container.py` is the composition root: `build_container(settings)` wires the embedder, vector store,
  retriever, pipeline, agent workflow, demo limits and optional persistence. API and CLI stay thin; tests inject
  fakes.
- Query flow (`pipeline.py`): `retriever.py` (hybrid: BM25 from `sparse.py` plus dense, RRF), then
  `agents/guardrail.py` (drops off-topic chunks), then a generate/evaluate loop (`agents/generator.py`,
  `agents/evaluator.py`) that keeps the best-scoring attempt. The bounded tool agent is `orchestration/workflow.py`
  (plan, approve, execute tools, write, verify); its tools are in `orchestration/`.
- Settings: `src/scrag/config.py` (`Settings`, pydantic-settings, `SCRAG_` prefix, reads `.env`, also accepts
  `GROQ_API_KEY`). `.env.example` lists the common subset only; `config.py` is the full list.
- Persistence: `src/scrag/persistence/`; migrations are `persistence/sql/NNNN_name.up.sql` and `.down.sql`.
- Demo: `demo.py` (rate limits, daily budget, answer cache) and recorded sample answers in `data/demo/`.
- Decisions are recorded in `docs/decisions/` (0001 to 0011, indexed in its README); `docs/planning/` holds the
  original audit and roadmap.

## Conventions

- New backends implement the protocol or ABC (`Embedder`, `VectorStore`, `ChatClient`) and are wired in
  `container.py`.
- Tunables go in `Settings` and are documented in `.env.example` and the README configuration table.
- Raise a `ScragError` subclass from `errors.py`; the API maps it to a status and a client-safe message.
- A schema change is a new numbered migration pair. Never edit an applied migration (ADR 0007).
- Tests run offline with `FakeEmbedder` and `FakeChatClient` from `tests/conftest.py`. Database behaviour is tested
  in `tests/test_persistence.py` (marker `postgres`).
- Ruff: line length 100, rules `E F I UP B SIM C4`. Annotate types; the package ships `py.typed`.
- Branches `feat/...`, `fix/...`, `docs/...`; recent commits use Conventional Commit prefixes (`docs:`, `ci:`,
  `chore(release):`). Add a `CHANGELOG.md` entry under "Unreleased" for each PR.
- A release bumps the version in `pyproject.toml`, `src/scrag/__init__.py`, `CITATION.cff` and `web/package.json`
  (`npm version <x.y.z> --no-git-tag-version` in `web/`); `tests/test_version.py` fails if they disagree.
- Never add a required paid service or a payment method to any account: the demo is free-tier by design.
- Workflows pin every action to a full commit SHA with a `# vX.Y.Z` comment, which Dependabot updates, and check
  out with `persist-credentials: false`. Keep both when adding a step.

## Gotchas

- Code must stay valid on Python 3.10 (ruff `target-version`, mypy `python_version`, CI matrix) although the local
  venv is 3.12.
- The embedding backend setting defaults to `auto`: fastembed if installed, else sentence-transformers. Both give
  the same vectors, so an index survives switching. The Docker image forces `fastembed` with one ONNX thread, and the
  default `embedding_batch_size` of 8 is deliberate (batch 32 added 229 MB; see the comment in `config.py`).
- Postgres tests skip unless `TEST_DATABASE_URL` is set (read at import). They truncate the `scrag` schema's tables,
  so point it only at a disposable database (`pgvector/pgvector:pg17`). FAISS tests skip without the `faiss` extra.
- A local `.env` is git-ignored and read by `Settings`. Tests are shielded by the autouse `_hermetic_env` fixture
  (strips `SCRAG_*`, `GROQ_API_KEY`, `OPENAI_API_KEY`, `DATABASE_URL`); new tests should build
  `Settings(_env_file=None, ...)`. Never commit keys or database URLs.
- Without an LLM key the container builds no pipeline: `/query` answers 503 while retrieval and ingest still work.
- Recorded demo answers in `data/demo/samples.json` are served only while the corpus fingerprint of `data/docs`
  matches. After editing a sample document, re-run `scripts/record_samples.py` (needs `GROQ_API_KEY`, spends quota).
  `.gitattributes` forces LF in `data/` and the pre-commit whitespace fixers skip it, so hashes match between
  Windows and Linux. Do not reformat files in `data/`.
- Model IDs in `config.py` follow the provider's catalogue (Groq retires models); a model that suddenly fails is
  usually retired, not a code bug.
- `npm run lint` in `web/` needs a prior `npm run build`, which generates `next-env.d.ts`. `NEXT_PUBLIC_*` values are
  baked in at build time, and the static export has no server code or secrets.
- The Node major (22) is set in `render.yaml`, CI and the `@types/node` pin, and Dependabot ignores its major bumps:
  move them together. The Docker base `python:3.12-slim` is likewise bumped by hand.
- The pre-commit hook pins its own ruff version, while CI and the venv take whatever `.[dev]` resolves. If they
  disagree on formatting, `.venv/Scripts/python -m ruff format --check .` is what CI runs.

## Knowledge graph

`graphify-out/` holds a locally generated graphify knowledge graph of this repository; it is gitignored.

- For architecture questions, read `graphify-out/GRAPH_REPORT.md` (most connected nodes and communities) before
  opening many files. Leave the folder out of searches and edits.
- After changing code, refresh it with `graphify update .` (AST only, no LLM calls).
