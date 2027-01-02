# Self-Correcting RAG

[![CI](https://github.com/syed-waleed-ahmed/Self-Correcting-RAG/actions/workflows/ci.yml/badge.svg)](https://github.com/syed-waleed-ahmed/Self-Correcting-RAG/actions/workflows/ci.yml)
[![CodeQL](https://github.com/syed-waleed-ahmed/Self-Correcting-RAG/actions/workflows/codeql.yml/badge.svg)](https://github.com/syed-waleed-ahmed/Self-Correcting-RAG/actions/workflows/codeql.yml)
[![Coverage](https://codecov.io/gh/syed-waleed-ahmed/Self-Correcting-RAG/graph/badge.svg)](https://codecov.io/gh/syed-waleed-ahmed/Self-Correcting-RAG)
[![Release](https://img.shields.io/github/v/release/syed-waleed-ahmed/Self-Correcting-RAG)](https://github.com/syed-waleed-ahmed/Self-Correcting-RAG/releases)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Self-Correcting RAG (SCRAG) answers questions about your documents and shows what each statement
rests on. It cites the passages it used, has a second model check every claim against them, searches
again when something is missing, and says so when the documents don't have the answer.

It is a REST API, a command line tool and a web UI over one Python core. It works with any
OpenAI-compatible model provider and runs on free tiers.

[Live demo](https://scrag-web.onrender.com) ·
[API explorer](https://scrag-api.onrender.com/docs) ·
[Documentation](docs/README.md) ·
[Changelog](CHANGELOG.md)

![The SCRAG workspace: conversations and documents on the left, an answer with numbered citations
and the line "5 of 5 claims supported" in the middle, and the cited passage highlighted in its
document on the right](docs/images/live-demo.jpg)

## Contents

- [Why](#why)
- [How it works](#how-it-works)
- [Results](#results)
- [Features](#features)
- [Quickstart](#quickstart)
- [Live demo](#live-demo)
- [Documentation](#documentation)
- [Limitations](#limitations)
- [Contributing](#contributing)
- [Security](#security)
- [Citation](#citation)
- [License](#license)

## Why

A plain RAG pipeline retrieves some passages, puts them into a prompt and hopes that the answer is
grounded in them. When such an answer is wrong, the usual reason is a passage that was not found, and
no amount of rewriting repairs that. SCRAG therefore corrects the evidence first and the wording
second, and reports what it could not support instead of hiding it.

## How it works

```mermaid
flowchart TB
  query([question]) --> retriever["Retriever<br/>BM25 keywords + local embeddings,<br/>fused with Reciprocal Rank Fusion"]
  retriever --> guardrail["Guardrail<br/>drops off-topic passages;<br/>is the rest enough?"]
  guardrail -->|"no: search once more<br/>for what is missing"| retriever
  guardrail -->|"nothing relevant"| abstain(["the documents don't cover this"])
  guardrail -->|yes| generator
  subgraph loop["Self-correction"]
    generator["Generator<br/>cites passages as [1]"] --> evaluator["Evaluator, another model<br/>checks each claim"]
    evaluator -->|"unsupported claim"| generator
  end
  evaluator -->|"something is missing"| retriever
  evaluator -->|"best attempt"| answer([answer, claims, citations, score])
```

1. **Retrieve.** Keyword and vector search run together and their rankings are fused.
2. **Filter.** The guardrail drops off-topic passages and says whether the rest is enough. If not,
   one more round of search looks for each missing thing.
3. **Answer.** The generator writes from the remaining passages only, and cites them.
4. **Check.** The evaluator lists the claims of the answer with the passages that support each. The
   score is the share of supported claims, computed in code.
5. **Correct.** Unsupported claims go back to the generator, missing facts go back to the search, and
   the best attempt is returned. Steps, model calls and time are bounded.

An ordinary question takes three model calls, a corrected one up to seven. The details are in
[Architecture](docs/architecture.md).

## Results

Each figure was measured and can be reproduced with the scripts in this repository.
[Evaluation](docs/evaluation.md) has the method, the intervals and what the figures do not show.

| Question | Data | Result |
| --- | --- | --- |
| Does the second search help? | MultiHop-RAG, 40 questions over several articles | **31** answered or declined rightly with it, 23 without it, 25 with one plain generation |
| | SQuAD 2.0, 40 questions about one paragraph | No: 30 with and without it, 29 with one plain generation |
| Does hybrid search find more than vectors alone? | SQuAD 2.0, 500 questions | **0.946** of the evidence in the top 5, against 0.876 |
| | MultiHop-RAG, 750 questions | **0.399**, against 0.287 |
| Does the evaluator notice wrong answers? | RAGTruth, 60 of 100 planned answers | **26 of 30** wrong answers found, 3 of 30 good ones doubted |
| Does it fit a free server? | Docker image, 0.1 CPU and 512 MB | 226 MB peak memory |

The second search has a price: about four model calls and five times the tokens of one plain
generation. Against that plain generation the gain is likely but not certain on 40 questions.

## Features

- **Citations you can open.** Each number in an answer leads to its passage, highlighted in the whole
  document.
- **Honest outcomes.** An answer is `passed`, `below_threshold` or `abstained`. An evaluator that
  fails is reported as `unavailable`, never as a low score.
- **Your documents.** TXT, Markdown, HTML, CSV, JSON, DOCX and PDF, with limits on size, pages and
  decompression. Keyword search works in every script.
- **An agent with tools.** It plans, runs document search, a calculator and read-only SQL in parallel,
  writes from the results and verifies the answer, within fixed limits.
- **Conversations and uploads.** With Postgres and pgvector, visitors get anonymous sessions, private
  uploads and history, all deleted after a fixed time.
- **Streaming.** Every step is sent as it happens; closing the connection stops the run.
- **Ready for a public demo.** Rate limits, daily budgets and recorded sample answers protect a free
  quota.
- **Observable.** Prometheus metrics, token usage and timings in every answer, optional OpenTelemetry
  tracing.
- **Few dependencies.** Embeddings run locally through ONNX, without PyTorch. Vector stores,
  embedders and model clients are replaceable.

## Quickstart

You need Python 3.10 or newer and an API key for a model provider. A free key from
[Groq](https://console.groq.com/keys) works with the default settings.

```bash
git clone https://github.com/syed-waleed-ahmed/Self-Correcting-RAG.git
cd Self-Correcting-RAG
python -m venv .venv
source .venv/bin/activate            # Windows (PowerShell): .venv\Scripts\Activate.ps1
pip install -e ".[onnx,docs]"
cp .env.example .env                 # then set GROQ_API_KEY in .env
```

### Command line

```bash
scrag ingest                                   # index the sample documents in data/docs
scrag query "What triggers self-correction?"   # ask a question
```

To use your own documents, set `SCRAG_DOCS_DIR` to their folder and run `scrag ingest` again.

### REST API

```bash
scrag serve                                    # http://localhost:8000, API explorer at /docs
curl -X POST localhost:8000/api/v1/query \
     -H 'content-type: application/json' \
     -d '{"query": "What does the BM25 parameter k1 control?"}'
```

The response, shortened:

```json
{
  "answer": "The BM25 parameter k1 controls term-frequency saturation, meaning that ... [1].",
  "evaluation_status": "passed",
  "evaluation_score": 1.0,
  "attempt_history": [
    {
      "number": 1,
      "judge_model": "openai/gpt-oss-120b",
      "claims": [{ "text": "k1 controls term-frequency saturation, ...", "supported": true, "documents": [1] }]
    }
  ],
  "used_chunks": [{ "source": "bm25-keyword-search.md", "text": "# BM25 keyword search...", "score": 0.48 }]
}
```

All endpoints, fields and error codes are in the [API reference](docs/api.md).

### Web UI

With the API running, in a second terminal (Node.js 22):

```bash
cd web
npm ci
NEXT_PUBLIC_API_BASE_URL=http://localhost:8000 npm run dev   # http://localhost:3000
```

### Docker

```bash
export GROQ_API_KEY=your_key_here
docker compose up --build                      # API on http://localhost:8000
```

## Live demo

Try it at **https://scrag-web.onrender.com**, or watch the
[silent video of 30 seconds](https://www.syedwaleedahmed.me/work/self-correcting-rag/#demo):

[![Play the demo video of Self-Correcting RAG](docs/images/demo-video.jpg)](https://www.syedwaleedahmed.me/work/self-correcting-rag/#demo)

The demo runs on free tiers. The API sleeps after 15 idle minutes, so the first request can take about
a minute, and live answers are limited per day. Questions and uploads are sent to the model provider
(Groq) and deleted from the demo after 24 hours. Please don't upload personal data.

## Documentation

| Document | What it covers |
| --- | --- |
| [Architecture](docs/architecture.md) | Components, the path of a question, the agent, storage, project layout |
| [API reference](docs/api.md) | Endpoints, requests and responses, streaming, errors, authentication |
| [Configuration](docs/configuration.md) | Every setting with its default |
| [Evaluation](docs/evaluation.md) | Method, results and limits of each measurement |
| [Deployment](docs/deployment.md) | Your own copy on free tiers, a private server, operation |
| [Free tiers](docs/free-tiers.md) | Limits of the services used, and how costs stay at zero |
| [Load testing](docs/load-testing.md) | Capacity, abuse and memory under load |
| [Threat model](docs/threat-model.md) | Trust boundaries, threats, controls and residual risks |
| [Decision records](docs/decisions/README.md) | Why the system is built this way |

## Limitations

- The evaluator is a model. `passed` means that it found a passage for each claim, not that the claim
  is true, and it misses some errors.
- SCRAG can answer a question that the documents only seem to answer. It did so for 8 of 20 such questions
  in SQuAD 2.0, as often as one plain generation.
- Questions that need several passages are the weak spot of the search: one search finds all the
  evidence for 14% of such questions in MultiHop-RAG.
- The comparisons of whole answers rest on 40 questions each. They show large effects, not small ones.
- The measurements are in English. Keyword search works in every script, but the default embedding
  model is made for English text.
- The default vector store searches exactly and in memory, which suits up to some hundred thousand
  passages. Use the FAISS backend beyond that.

## Contributing

Bug reports, documentation fixes, new retrieval or embedding backends, evaluation data and UI work are
welcome. [CONTRIBUTING.md](CONTRIBUTING.md) explains the setup, the checks and the pull request process.
Everyone who takes part follows the [code of conduct](CODE_OF_CONDUCT.md).

## Security

Please report vulnerabilities privately, as described in [SECURITY.md](SECURITY.md), and not in a
public issue. The [threat model](docs/threat-model.md) lists the controls and what they leave open.

## Citation

If you use SCRAG in your work, cite it with the metadata in [CITATION.cff](CITATION.cff), or through
"Cite this repository" on GitHub.

## License

Released under the [MIT License](LICENSE).
