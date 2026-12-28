# 0014: The evaluator lists claims, and code computes the score

**Status:** Accepted (2026-12-28). Implemented in 0.8.0.

**Context.**
- The evaluator returned one number and one sentence. Nobody could tell which part of an
  answer it doubted, and "I am not sure" could pass with a score of 1.00.
- A reply of `3` (of 10) was read as 1.0, because values above 1 were clamped.
- Generator and evaluator were the same model, which shares its blind spots.

**Decision.**
- The evaluator lists every factual claim with the numbers of the passages that state it.
  The score is the share of supported claims and is computed in code. A claim counts as
  supported only if it names a passage that exists.
- An answer passes only if all its claims are supported (`SCRAG_EVAL_THRESHOLD` is 1.0, it was
  0.7). On human-labelled answers a limit of 0.7 found a third of the wrong ones, "any
  unsupported claim" eleven of twelve (`docs/evaluation.md`).
- An answer that declines gets no score and the status `abstained`. So does one that says
  something true but not what was asked: its share of supported claims would be 1.00.
- "The documents do not say who pays" is not a claim, so that saying it costs nothing.
- A number outside 0 to 1 is an unusable reply, not a grade.
- The evaluator is another model than the generator by default (`openai/gpt-oss-120b`). On
  Groq each model has its own free quota, so this also spreads the load.
- Providers that can enforce a JSON schema are asked to. If a model can't, the client
  remembers it and asks for plain JSON.
- Passages, answers and questions reach every agent inside tags that their text can't
  close, with the note that they are data and not instructions.
- The generator cites passages as `[1]`. Citations of passages that don't exist are removed
  in code.

**Consequences.**
- The UI can show which claim is unsupported and open the passage behind each citation.
- Verdicts are longer: the evaluator needs up to 2,048 output tokens.
- Scores are coarser and not comparable with those of earlier versions: an answer with three
  claims can only get 0, 0.33, 0.67 or 1.
- `below_threshold` now includes good answers with one doubtful statement. The claims say
  which one it is, and such answers are not cached.
- The evaluator is still a model and can be wrong. `docs/evaluation.md` has its measured
  error rates.
