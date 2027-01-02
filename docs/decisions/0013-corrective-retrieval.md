# 0013: A correction improves the evidence before the wording

- **Status:** accepted
- **Date:** 2026-12-28

## Context

Writing an answer again adds no evidence. Measured on the sample documents, it never changed an outcome and
took 2.6 times the tokens, because every wrong answer lacked a passage
([evaluation](../evaluation.md#why-a-correction-searches-again)). Research points the same way:
self-correction without outside evidence often doesn't help
([Huang et al.](https://arxiv.org/abs/2310.01798)), while a second search
([CRAG](https://arxiv.org/abs/2401.15884)) and a check whether the context is sufficient
([Sufficient Context](https://arxiv.org/abs/2411.06037)) do.

## Decision

- The guardrail also says whether the passages are enough. If not, it names up to three searches, one for each
  thing that is missing.
- The evaluator names what the answer lacks.
- Either of them can start one more round of search (`SCRAG_MAX_CORRECTIVE_SEARCHES`). Only passages that are
  new to the run are graded, all in one call.
- Evidence only grows during a run, so `[2]` means the same passage in every draft.
- Rejected passages are not used. If nothing relevant is left, the answer is that the documents don't cover the
  question, with the status `abstained`. Unchecked passages are used only when the guardrail itself is down.
- A draft is written again only if a claim is unsupported or the search found something new.
- If the second search fails, the run continues with what it has. If it has nothing, it fails instead of
  claiming that the documents don't cover the question.

## Consequences

- An ordinary question takes three model calls, a corrected one up to seven.
- On 40 public questions over several articles, the pipeline gives 31 right outcomes with the second search and
  23 without it, and no question got worse
  ([evaluation](../evaluation.md#a-second-search-answers-more-of-the-hard-questions)). On 40 questions about one
  paragraph it gives 30 with and without it, because the first search already finds the passage
  ([evaluation](../evaluation.md#on-questions-about-one-paragraph-a-second-search-changes-nothing)).
- If the guardrail rejects a passage by mistake, that can cost an answer. Rejected passages are returned with
  their scores, so that a reader can see it.
