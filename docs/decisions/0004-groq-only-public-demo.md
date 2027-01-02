# 0004: The public demo uses Groq only

- **Status:** accepted
- **Date:** 2026-11-10

## Context

The demo needs a free model provider that may be used by visitors from Europe. The terms of the Gemini API
require its paid service for that. Groq's free plan has no such rule, but Groq retires models with little
notice.

## Decision

- All model calls of the demo go to Groq: `qwen/qwen3.8-27b` for the guardrail and the answers, and
  `openai/gpt-oss-120b` for the evaluator.
- The fallback models are other models on Groq, because its limits apply to each model separately.
- The guardrail grades all passages in one call, which saves requests.
- The evaluation scripts can also use Cloudflare Workers AI, with public datasets only.

## Consequences

- The questions of visitors go to one provider only.
- An outage of Groq stops live answers. Recorded answers and search keep working.
- Any other endpoint that is compatible with OpenAI's API can be configured for a deployment of your own.
