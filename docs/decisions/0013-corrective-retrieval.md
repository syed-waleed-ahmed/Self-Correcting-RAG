# 0013: Correct the evidence before the wording

**Status:** Accepted (2026-12-28). Implemented in 0.8.0. Extended after it: one round
searches for everything that is missing, not for one thing (see the end).

**Context.**
- Until 0.7.7 the only correction was to write the answer again. Measured on our own
  corpus (`docs/evaluation.md`), that never changed an outcome and cost about 2.6 times
  the tokens. Every wrong answer lacked a passage that retrieval had missed, and writing
  again can't add one.
- When the guardrail rejected every passage, the pipeline used all of them anyway. The
  generator then saw exactly the text that had been judged irrelevant.
- The literature agrees: self-correction without outside evidence often doesn't help
  ([Huang et al.](https://arxiv.org/abs/2310.01798)), while a second search
  ([CRAG](https://arxiv.org/abs/2401.15884)) and a check whether the context is sufficient
  ([Sufficient Context](https://arxiv.org/abs/2411.06037)) do.

**Decision.**
- The guardrail's one batched call also says whether the kept passages are enough and, if
  not, what to search for. The evaluator names what the answer lacks.
- Either of them can start one more search (`SCRAG_MAX_CORRECTIVE_SEARCHES`). Only passages
  that the run has not seen yet are graded. For something the answer lacks, they are graded
  against that, not against the whole question.
- Evidence only grows during a run, so `[2]` means the same passage in every draft.
- Rejected passages are never used. If nothing relevant is left, the run says that the
  documents don't cover the question, with the status `abstained` and without calling the
  generator. Only an outage of the guardrail lets unfiltered passages through.
- A draft is written again only if a claim was unsupported or the search found something.
- Of two equally well supported drafts the complete one is returned, then the one that had
  more passages to go by.
- If the second search fails, for example because the database is down, the run goes on with
  what it has. Only when it has nothing does it fail: "not covered" would be a guess.

**Consequences.**
- An ordinary question still takes three LLM calls. A corrected one takes up to seven.
- `abstained` is a new value of `evaluation_status`. It ranks above an answer without support
  for most of its claims, and below any other.
- A wrong "not relevant" from the guardrail now costs an answer instead of being hidden.
  Rejected passages are returned with their scores, so that this can be seen.

**Extension: one search for each gap.** In 0.8.0 the guardrail gave one search query. A
question with two gaps got a search for one of them, and as the run had no search left, the
answer said that the documents don't cover the other, although they do. Now the guardrail
gives up to three queries, one for each thing that is missing. They run in the same round, and
one call grades what they found (at most three new passages for each), so a corrected run takes
no more LLM calls than before.
