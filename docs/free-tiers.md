# Free tiers

The public demo runs on free plans only. This page lists the limits of the
services it uses, what could cost money, and how to keep it at zero.

Providers change their free plans without notice. Each section names the date on which it was checked, so
read the linked page before you rely on a number.

## Services in use

| Need | Service | At the limit |
| --- | --- | --- |
| API | [Render Free](#render) | Without a card: suspended until the next month |
| Web UI | Render static site, with a mirror on GitHub Pages | As above |
| Database, optional | [Neon Free](#neon) | Writes fail; nothing is billed |
| Language models | [Groq free plan](#groq) | Requests are refused, and SCRAG uses a fallback model |
| Language models for the evaluation scripts | [Cloudflare Workers AI](#cloudflare-workers-ai) | Requests are refused |
| CI | [GitHub Actions](#github-actions) | Free for public repositories |
| Embeddings | fastembed, inside the API | No service and no limit |

## Limits

### Render

Checked on 2026-11-10: [free plan](https://render.com/docs/free), [pricing](https://render.com/pricing)

- 0.1 CPU and 512 MB of memory. SCRAG's image peaks at 226 MB in CI.
- The service sleeps after 15 minutes without requests and needs about a minute to wake.
- 750 instance hours a month for all free services together. One service that never sleeps uses at most 744.
- 5 GB of outgoing traffic and 500 build minutes a month.
- No persistent disk: local files are lost at every restart.

**This is the only service in use that could bill by itself.** With a card on file, traffic beyond 5 GB costs
$0.15 per GB, and build minutes beyond 500 cost $5 per 1,000. Without a card, free services are suspended
instead.

### Neon

Checked on 2026-11-10: [limits](https://neon.com/faqs/free-plan-limits-and-quotas)

- 100 compute hours a month, 1 GB of storage and 5 GB of traffic for each project.
- The database sleeps after 5 minutes and wakes with the next connection.
- SCRAG stays far below the storage limit, because `SCRAG_PERSISTENCE_MAX_DOCUMENTS` caps the number of
  stored documents.

### Groq

Checked on 2026-12-22: [rate limits](https://console.groq.com/docs/rate-limits),
[retired models](https://console.groq.com/docs/deprecations)

For each of the three models in use: 10 requests and 8,000 tokens a minute, 100 requests and 200,000 tokens a
day. The limits apply to the whole organization, so several projects with one account share them.

An answer needs two requests to the main model and one to the evaluator's. A follow-up question, a second
search and a second draft can raise that to five and two. The demo's 30 live runs a day therefore need 60 to
150 and 30 to 60 requests. Beyond 100, the fallback models answer.

### Cloudflare Workers AI

Checked on 2026-12-29: [pricing](https://developers.cloudflare.com/workers-ai/platform/pricing/)

10,000 neurons a day on the Workers Free plan. In the evaluation on SQuAD 2.0, a request took about 54 neurons
with `qwen3.8-27b` and 44 with `gpt-oss-120b`, by its tokens and the price list. Only the evaluation scripts
use it, with public datasets. Questions of the demo's visitors never go there.

### GitHub Actions

Checked on 2026-11-10:
[billing](https://docs.github.com/en/billing/concepts/product-billing/github-actions)

Standard runners are free for public repositories. A fork that you make private has a monthly allowance
instead.

## Keeping the cost at zero

- **Add no payment method** to any of these services, and stay on the free plans.
- **Keep the demo's limits on.** `SCRAG_DEMO_MODE` caps live runs, sessions, uploads and requests.
- **Send no keep-alive requests.** They use up instance hours and work around the provider's rules.

### Monthly check

- [ ] Render: free plan, no card, usage below 750 hours, 5 GB and 500 build minutes.
- [ ] Neon: free plan, storage and compute hours below their limits.
- [ ] Groq: free plan, and all configured models are still offered.
- [ ] Cloudflare, if you use it: Workers Free plan.
- [ ] GitHub: the repository is public, and Actions shows no billable minutes.
- [ ] Every billing page shows 0 for the period.

## Alternatives

Checked on 2026-11-10.

| Service | Assessment |
| --- | --- |
| [Supabase Free](https://supabase.com/pricing) | Works as the database. 500 MB, and a project pauses after a week without use until someone resumes it |
| [Vercel Hobby](https://vercel.com/docs/plans/hobby) | Works for the web UI. For personal, non-commercial use only; features stop at their limit instead of being billed |
| [Ollama](https://ollama.com) | Works for local development, without a provider |
| [Google Gemini API, free plan](https://aistudio.google.com/docs/terms) | Not for a public demo: its terms require the paid service for apps that people in the EEA, Switzerland or the UK can use |
| [Upstash Redis](https://upstash.com/pricing/redis) | Not needed ([ADR 0005](decisions/0005-in-process-demo-limits.md)). With a card on file it bills by use |
| Hugging Face Spaces | Docker and Gradio Spaces need a paid plan |
| Qdrant Cloud | A free cluster is deleted after four weeks without use |
