# 0014: The evaluator lists claims, and code computes the score

- **Status:** accepted
- **Date:** 2026-12-28

## Context

An evaluator that returns one number doesn't say which part of an answer it doubts. "I am not sure" can get
the best score, and a 3 of 10 can be misread as a 1.0. A model that grades its own answer also shares its
blind spots.

## Decision

- The evaluator lists every factual claim with the passages that state it. The score is the share of supported
  claims, computed in code. A claim counts as supported only if it names a passage that exists.
- An answer passes only if all claims are supported (`SCRAG_EVAL_THRESHOLD` is 1.0).
- An answer that declines, or that doesn't answer the question, gets the status `abstained` and no score.
- The evaluator is another model than the one that writes the answer.
- A reply that can't be used is an error, not a grade. Providers that can enforce a JSON schema are asked to.
- Questions, answers and passages reach each model inside tags that their text can't close, marked as data.
- Answers cite passages as `[1]`. Code removes citations of passages that don't exist.

## Consequences

- A reader sees which claim is doubted and can open the passage behind each citation.
- On answers that people marked, a limit of 0.7 would find 13 of 30 wrong ones, and any unsupported claim finds
  26 of 30. That test has 60 of its 100 answers so far
  ([evaluation](../evaluation.md#the-evaluator)).
- The check takes about twice the tokens of a single score.
- Scores are coarse: an answer with three claims can get 0, 0.33, 0.67 or 1.
- `below_threshold` includes good answers with one doubtful statement. The list of claims says which one.
- The evaluator is a model and can be wrong. Its error rates are published.
- A claim that the documents support can still answer another question than the one asked. On 40 questions about
  one paragraph, the pipeline gave nine wrong answers, and the evaluator passed them all
  ([evaluation](../evaluation.md#on-questions-about-one-paragraph-a-second-search-changes-nothing)).
