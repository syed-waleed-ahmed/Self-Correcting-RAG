# 0004: The public demo uses Groq only

**Status:** Accepted (2026-11-10).

**Context.** The Gemini API terms (effective 2026-03-23) require Paid Services
when an API client is made available to users in the EEA, Switzerland or the
UK. A public demo is reachable from all of them. Groq's free tier has no such
restriction, but Groq retires models with little notice.

**Decision.**
- The demo uses Groq with `qwen/qwen3.8-27b` for the guardrail and the generator,
  and `openai/gpt-oss-120b` for the evaluator
  ([ADR 0014](0014-claim-level-evaluation.md)).
- The guardrail scores chunks in one batched call, saving requests.
- The fallback models are other Groq models, because limits apply per model:
  `openai/gpt-oss-120b`, then `openai/gpt-oss-20b`.
- Ollama is for local development only. The evaluation scripts may also ask
  Cloudflare Workers AI, with public datasets and never with visitors' text.

**Consequences.**
- One provider is a single point of failure.
- The demo degrades to recorded sample answers and retrieval-only search
  rather than failing completely.
