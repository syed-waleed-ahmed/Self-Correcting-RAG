# Deployment

SCRAG is one container image and one static website. This guide shows how to run them for free, as the
public demo does, or as a private server.

- [What runs where](#what-runs-where)
- [Deploy your own copy](#deploy-your-own-copy)
- [Optional database](#optional-database)
- [Verify a deployment](#verify-a-deployment)
- [Other ways to host it](#other-ways-to-host-it)
- [Operating the demo](#operating-the-demo)
- [Leaving it unattended](#leaving-it-unattended)
- [Roll back](#roll-back)

## What runs where

| Part | Host | Address of the public demo |
| --- | --- | --- |
| Web UI | Render static site, built from `web/` | https://scrag-web.onrender.com |
| Web UI, mirror | GitHub Pages | https://syed-waleed-ahmed.github.io/Self-Correcting-RAG/ |
| API | Render Free web service, built from the `Dockerfile` | https://scrag-api.onrender.com |
| Database, optional | Neon Free, PostgreSQL with pgvector | |

The sample documents, their index and the embedding model are part of the image, so the API answers
questions without a database. The database adds sessions, uploads and history.

All parts run on free plans, and no payment method is needed. [Free tiers](free-tiers.md) lists the limits
of each service and what could cost money.

## Deploy your own copy

You need a fork of this repository and free accounts at Render and Groq.

### 1. Point the configuration at your own addresses

Edit `render.yaml` in your fork:

| Setting | Value |
| --- | --- |
| `SCRAG_CORS_ALLOW_ORIGINS` | The addresses of your web UI, for example `https://<your-web-service>.onrender.com` |
| `NEXT_PUBLIC_API_BASE_URL`, under `scrag-web` | The address of your API |
| `connect-src` in the `Content-Security-Policy` header, under `scrag-web` | The address of your API |

Service names on Render are global. If `scrag-api` is taken, Render adds a suffix, and you have to use the
address that it shows.

### 2. Create the services

1. Open https://dashboard.render.com and sign in with GitHub.
2. Choose **New**, then **Blueprint**, and select your fork and its `main` branch. Render reads
   `render.yaml` and proposes the API, on the Free plan in Frankfurt, and the static site.
3. Enter the two values Render asks for:
   - `GROQ_API_KEY`: a key from https://console.groq.com/keys. It stays on the server and is never sent to
     a browser.
   - `SCRAG_DATABASE_URL`: leave it empty, or use the address of your [database](#optional-database).
4. Choose **Apply**. The first build takes a few minutes.

Render generates `SCRAG_API_AUTH_TOKEN` itself. It is the operator's credential, for example for `/ingest`.

### 3. Publish the mirror on GitHub Pages (optional)

1. In the settings of your fork, open **Pages** and set the source to **GitHub Actions**.
2. Set the repository variable with the address of your API and start the workflow:

   ```bash
   gh variable set SCRAG_API_BASE_URL --body "https://<your-service>.onrender.com"
   gh workflow run pages.yml
   ```

Then [verify the result](#verify-a-deployment).

## Optional database

1. Create a **Free** project at https://neon.com in **AWS Europe Central 1 (Frankfurt)**, next to the API.
2. Under **Connect**, choose the **pooled** connection and copy its address. It starts with
   `postgresql://` and ends with `?sslmode=require`.
3. In the Render dashboard, open the API's **Environment** page and add it as `SCRAG_DATABASE_URL`. It
   contains a password, so never commit it. Saving restarts the service.

The API connects on the first request that needs the database, enables the `vector` extension and applies
the migrations. To check it:

```bash
curl -s -X POST https://<your-service>.onrender.com/api/v1/sessions   # returns a session token
curl -s https://<your-service>.onrender.com/api/v1/health             # "persistence": "ok"
```

Before its first use, `/health` reports `"persistence": "unknown"`.

**Supabase works as well.** Use the address of its transaction pooler (port 6543), because its direct
connections need IPv6 and Render has IPv4 only. A free Supabase project pauses after a week without use, and
has to be resumed by hand ([ADR 0008](decisions/0008-postgres-persistence-design.md)).

## Verify a deployment

```bash
python scripts/smoke.py --base-url https://<your-service>.onrender.com --live-query
```

The script checks the health, the search, a recorded answer, the protections and one live answer. Then open
the web UI:

- the foot of the left panel shows **Connected** and the model;
- a sample question shows a recorded answer with its date;
- **Run live** answers the same question again;
- **Search only** lists the ranked passages.

## Other ways to host it

### A private server

With `SCRAG_API_AUTH_TOKEN` set and `SCRAG_DEMO_MODE` off, every endpoint except `/health`, `/demo` and the
API documentation asks for the operator's credential. Send it next to the token of a session:

```bash
API=http://localhost:8000/api/v1 TOKEN=...   # the value of SCRAG_API_AUTH_TOKEN
curl -s -X POST $API/sessions -H "Authorization: Bearer $TOKEN"
curl -s -X POST $API/documents -H "Authorization: Bearer $TOKEN" \
  -H "X-Session-Token: scs_..." -F file=@notes.md
```

Operators can also be identified by a JWT; see [Configuration](configuration.md#administrators).

The web UI has no login, so it can't use a private API. To use both on your own server, leave the token
unset and keep the server on a network that you trust, or behind a proxy that asks for a login.

### The image on your own machine

```bash
docker build -t scrag .
docker run --rm -p 8000:8000 -e GROQ_API_KEY=... scrag
python scripts/smoke.py --base-url http://localhost:8000 --live-query
```

Add `-e SCRAG_DEMO_MODE=true` to run it with the limits of the public demo.

### The web UI on Vercel

Import the repository at https://vercel.com, set **Root Directory** to `web` and `NEXT_PUBLIC_API_BASE_URL`
to the address of your API. Then add the address of the new site to `SCRAG_CORS_ALLOW_ORIGINS`.

## Operating the demo

### Cold starts

The API sleeps after 15 minutes without visitors, and the next request takes about a minute. The web UI says
that the server is waking up. Don't send requests just to keep it awake, because that works around the
provider's rules. The database also sleeps and wakes by itself.

### Quotas

Live answers and uploads are limited in layers:

| Limit | Setting | Default |
| --- | --- | --- |
| Live runs of all visitors in a day | `SCRAG_DEMO_DAILY_QUERY_BUDGET` | 30 |
| Live runs of one visitor in a day; an agent run counts as 2 | `SCRAG_DEMO_CLIENT_DAILY_RUNS` | 10 |
| New sessions of one visitor in a day | `SCRAG_DEMO_CLIENT_DAILY_SESSIONS` | 10 |
| Uploads of one visitor in a day | `SCRAG_DEMO_CLIENT_DAILY_UPLOADS` | 20 |
| Requests of one visitor in a minute | See [Configuration](configuration.md) | |

Days are in UTC. Recorded answers to the sample questions use no quota. The
[threat model](threat-model.md) explains what each limit protects, and [Load testing](load-testing.md) shows
how the limits behave.

### Models

Providers retire free models, sometimes with little notice. If a model is gone or over its limit, SCRAG uses
the next one in `SCRAG_LLM_FALLBACK_MODELS` and logs `falling back to ...`. To replace a model for good, pick
one from https://console.groq.com/docs/models and set `SCRAG_GENERATOR_MODEL`, `SCRAG_GUARDRAIL_MODEL` or
`SCRAG_EVALUATOR_MODEL`. If questions fail with `llm_error`, the fallback models are gone too.

### Visitor addresses

The limits count requests by address, so the API has to know the visitor's real one. On Render it is in
`CF-Connecting-IP`, and `render.yaml` sets `SCRAG_FORWARDED_IP_HEADER` to that. Cloudflare overwrites any
value that a client sends.

Don't use `X-Forwarded-For` there: a client can write its first entry, and the last one belongs to a proxy
that all visitors share.

To check it, send about 30 quick requests to `/search`. Exactly 3 should be answered before the limit
applies. If more are answered, the address of a shared proxy is being counted.

### Sample answers

The recorded answers in `data/demo/samples.json` are used only while the sample documents are unchanged.
After an edit in `data/docs`, record them again and commit the file:

```bash
python scripts/record_samples.py    # needs GROQ_API_KEY, runs about 8 live questions
```

## Leaving it unattended

The demo is built to run without supervision:

- **Deploys:** every merge into `main` deploys the API, and a change in `web/` the web UI.
- **Monitoring:** `.github/workflows/live-check.yml` tests the live API and both websites once a day, without
  using quota. GitHub sends an email if it fails.
- **Updates:** Dependabot proposes updates once a month and security fixes at once. CI tests each of them.
- **Clean-up:** the API deletes expired sessions with their uploads and history whenever the database is in
  use, at most once an hour.

These tasks need a person:

| When | What to do |
| --- | --- |
| An update from Dependabot passes CI | Merge it |
| An update fails CI | Read the failing check. If a new major version breaks something, close the pull request or adapt the code |
| The live check fails | Open the run: its log names the check that failed. Replace retired models as [above](#models). After an outage of a provider, start the workflow again |
| On the first of a month | Go through the [monthly check](free-tiers.md#monthly-check) of plans and usage |
| After 60 days without a commit | GitHub pauses scheduled workflows and sends an email first. Enable them again on the **Actions** page |
| A key has leaked | Create a new one at the provider, update it on Render and delete the old one |

## Roll back

- **API and web UI on Render:** in the dashboard, deploy the last good version again.
- **GitHub Pages:** run the workflow again for an earlier commit.
- **Database:** `scrag db downgrade --to <version> --yes` reverts the migrations after that version and
  **deletes the data in the tables they added**. Make a backup with `pg_dump` before a new migration reaches
  a database that matters.
