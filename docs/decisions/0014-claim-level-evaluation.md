# 0014: The evaluator lists claims, and code computes the score

**Status:** Accepted (2026-12-28), implemented in 0.8.0.

**Context.**
- An evaluator that returns one number and one sentence doesn't say which part of an answer
  it doubts, and "I am not sure" can pass with a score of 1.00.
- Such a number is easily misread: a `3` (of 10) that is cut to the range 0 to 1 is a 1.0.
- A model that grades its own answer shares the blind spots of the answer.

**Decision.**
- The evaluator lists every factual claim with the numbers of the passages that state it.
  The score is the share of supported claims and is computed in code. A claim counts as
  supported only if it names a passage that exists.
- An answer passes only if all its claims are supported (`SCRAG_EVAL_THRESHOLD` is 1.0). On
  human-labelled answers a limit of 0.7 found a third of the wrong ones, "any unsupported
  claim" eleven of twelve ([evaluation](../evaluation.md)).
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
- Scores are coarse: an answer with three claims can only get 0, 0.33, 0.67 or 1. They are not
  comparable with those of releases before 0.8.0.
- `below_threshold` includes good answers with one doubtful statement. The claims say
  which one it is, and such answers are not cached.
- The evaluator is still a model and can be wrong. `docs/evaluation.md` has its measured
  error rates.
