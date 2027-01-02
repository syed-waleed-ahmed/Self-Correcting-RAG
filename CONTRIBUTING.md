# Contributing

Thank you for helping to improve SCRAG. This guide covers the setup, the checks and the way to a merged pull
request.

Everyone who takes part follows the [code of conduct](CODE_OF_CONDUCT.md). Report security problems
[in private](SECURITY.md), never in an issue.

- [Ways to contribute](#ways-to-contribute)
- [Setup](#setup)
- [Checks](#checks)
- [Guidelines](#guidelines)
- [Pull requests](#pull-requests)
- [Releases](#releases)

## Ways to contribute

- **Report a bug** or **suggest a feature** with the issue forms. A bug report needs the smallest steps that
  show the problem, the version or commit, and the `X-Request-ID` of the response if there is one. Remove keys
  and session tokens first.
- **Improve the documentation.** Small corrections can go straight into a pull request.
- **Change the code.** For anything larger than a fix, open an issue first, so that we can agree on the
  approach.

## Setup

You need Python 3.10 or newer, and Node.js for the web UI.

```bash
git clone https://github.com/syed-waleed-ahmed/Self-Correcting-RAG.git
cd Self-Correcting-RAG
python -m venv .venv
source .venv/bin/activate            # Windows (PowerShell): .venv\Scripts\Activate.ps1
pip install -e ".[onnx,docs,dev]"
cp .env.example .env                 # add GROQ_API_KEY to ask real questions
pre-commit install
```

| Extra | Adds |
| --- | --- |
| `dev` | Tools for tests, style, types and audits, and the libraries that the database and JWT tests need |
| `onnx` | fastembed, the small embedding backend that the Docker image uses |
| `docs` | Reading PDF files |
| `local` | sentence-transformers, the embedding backend with PyTorch |
| `faiss` | The FAISS vector store |
| `load` | Load tests |

The tests need no key, no model and no network. `pip install -e ".[dev]"` is enough to run them.

### Web UI

The web UI is in `web/`, a Next.js application that is exported as static files:

```bash
cd web
npm ci
NEXT_PUBLIC_API_BASE_URL=http://localhost:8000 npm run dev    # while `scrag serve` runs
```

## Checks

Run this before you open a pull request:

```bash
python scripts/verify.py          # style, format, types and tests
python scripts/verify.py --fix    # corrects style and format first
```

CI runs the same with Python 3.10, 3.11 and 3.12. It also runs the image with 512 MB of memory, audits the
dependencies and scans the code.

**Database tests** are skipped unless there is a database. They empty the tables of the `scrag` schema, so use
one that you can throw away:

```bash
docker run -d --rm -e POSTGRES_PASSWORD=pg -p 5432:5432 pgvector/pgvector:pg17
export TEST_DATABASE_URL=postgresql://postgres:pg@localhost:5432/postgres
pytest tests/test_persistence.py
```

**FAISS tests** are skipped unless the `faiss` extra is installed.

**Web UI:**

```bash
cd web
npm run build && npm run lint && npm test
# Browser tests against a fake API, in your installed Chrome (on Windows: Edge):
NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8101 npm run build && npm run e2e
# In Firefox and WebKit as well:
npx playwright install firefox webkit && npm run e2e:all
```

## Guidelines

- **Test what you change.** Tests run offline with the fake embedder and the fake model client in
  `tests/conftest.py`.
- **Keep functions small and typed.** The package ships its types.
- **Depend on interfaces.** A new backend implements `Embedder`, `VectorStore` or `ChatClient`. See
  [Extending SCRAG](docs/architecture.md#extending-scrag).
- **Put settings in `src/scrag/config.py`.** Describe each one in
  [the configuration page](docs/configuration.md) and, if it is a common one, in `.env.example`. A test
  compares the page with the code.
- **Raise errors from `src/scrag/errors.py`.** The API turns them into a status and a safe message.
- **Change the database with a migration.** Add a numbered pair of files in `src/scrag/persistence/sql/`, and
  never edit one that was released.
- **Treat text from documents and models as data.** It reaches a prompt only through
  `src/scrag/agents/_prompting.py`.
- **Keep it free to run.** Don't add a service that has to be paid for. The image must stay below 450 MB of
  memory.
- **Commit no secrets,** not even in tests or screenshots.
- **Keep the documentation true.** Update the pages that describe what you change. Add a
  [decision record](docs/decisions/README.md) for a decision that shapes the system.

## Pull requests

1. Create a branch from `main`, named `feat/...`, `fix/...` or `docs/...`.
2. Make one change for each pull request. Smaller ones are reviewed sooner.
3. Write commit messages as [Conventional Commits](https://www.conventionalcommits.org), for example
   `fix: keep the cells of a table apart`.
4. Add an entry under "Unreleased" in the [changelog](CHANGELOG.md) if users will notice the change.
5. Open the pull request and fill in the template. All checks have to pass before it is merged.

By contributing, you agree that your work is published under the [MIT licence](LICENSE).

## Releases

For maintainers. A release is a pull request that

1. sets the version in `pyproject.toml`, `src/scrag/__init__.py`, `CITATION.cff` (with the date) and
   `web/package.json` (with `npm version <x.y.z> --no-git-tag-version` in `web/`);
2. gives the "Unreleased" section of the changelog the version and the date, starts a new one and updates the
   links at the end of the file.

`tests/test_version.py` fails if these don't agree. After the merge, publish a GitHub release with the tag
`v<x.y.z>` on `main`.
