# 0013: Correct the evidence before the wording

**Status:** Accepted (2026-12-28), implemented in 0.8.0 and 0.8.1.

**Context.**
- Writing an answer again adds no evidence. In the releases before 0.8.0 it was the only
  correction. Measured on our own corpus ([evaluation](../evaluation.md)), it never changed
  an outcome and cost about 2.6 times the tokens: every wrong answer lacked a passage that
  retrieval had missed.
- When the guardrail rejects every passage, using them anyway shows the generator exactly the
  text that was judged irrelevant.
- The literature agrees: self-correction without outside evidence often doesn't help
  ([Huang et al.](https://arxiv.org/abs/2310.01798)), while a second search
  ([CRAG](https://arxiv.org/abs/2401.15884)) and a check whether the context is sufficient
  ([Sufficient Context](https://arxiv.org/abs/2411.06037)) do.

**Decision.**
- The guardrail's one batched call also says whether the kept passages are enough and, if
  not, what to search for: up to three queries, one for each thing that is missing. With a
  single query, a question with two gaps would get a search for one of them, and the answer
  would say that the documents don't cover the other, although they do.
- The evaluator names what the answer lacks.
- Either of them can start one more round of search (`SCRAG_MAX_CORRECTIVE_SEARCHES`). All
  queries run in that round, and one call grades what they found (at most three new passages
  for each), so several gaps take no more LLM calls than one. Only passages that the run has
  not seen yet are graded. For something the answer lacks, they are graded against that, not
  against the whole question.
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
- On 40 questions of MultiHop-RAG the pipeline gets 31 right with the second search and 23
  without it, and no question got worse through it
  ([evaluation](../evaluation.md#a-second-search-answers-more-of-the-hard-questions-2027-01-01)).
- `abstained` is a value of `evaluation_status`. It ranks above an answer without support
  for most of its claims, and below any other.
- A wrong "not relevant" from the guardrail costs an answer instead of being hidden.
  Rejected passages are returned with their scores, so that this can be seen.
