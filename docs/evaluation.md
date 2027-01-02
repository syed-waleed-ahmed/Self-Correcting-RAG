# Evaluation

This page reports what has been measured about SCRAG, how, and what the figures do not show. Each result
names its data and date, and the scripts and reports are in this repository.

- [Summary](#summary)
- [Run it yourself](#run-it-yourself)
- [Search](#search)
- [Answers](#answers)
- [The evaluator](#the-evaluator)
- [Why a correction searches again](#why-a-correction-searches-again)
- [Memory and speed](#memory-and-speed)
- [Limitations](#limitations)

## Summary

| Question | Answer | Basis |
| --- | --- | --- |
| Does hybrid search beat vectors alone? | **Yes** on hard questions: 0.946 of the evidence against 0.876, and 0.399 against 0.287. The gain comes from the keyword half | 500 and 750 public questions |
| Does a second search give more right answers? | **Yes, if the answer is spread over several texts:** 31 of 40 instead of 23. Against one plain generation (25) the gain is likely, not certain | 40 public questions |
| | **No, if it is in one paragraph:** 30 of 40 with and without it, 29 with one plain generation | 40 public questions |
| Do the checks stop an answer that the documents don't give? | **Not if they have something close to it:** 8 of 20 such questions were answered, as many as with one plain generation | 20 public questions |
| Does the evaluator notice wrong answers? | The default model found 26 of 30 and doubted 3 of 30 good ones; the smaller fallback found 31 of 50 | 60 and 100 answers marked by people |
| Does a reranker help? | For questions about one fact, slightly. For questions over several passages it does harm, so it is off | 500 and 750 public questions |
| Are the answers better than those of release 0.7.7? | Not measured yet. Its first search is as good as today's | 500 and 750 public questions |

Two measurements are still running, because they depend on free daily quotas: the comparison of answers
with those of release 0.7.7, and the second half of the evaluator's test with the default model.

### Reading the figures

- **Evidence found** is the share of the passages that a question needs, by the dataset's own labels, that
  are among the top 5.
- **Intervals** are 95% intervals. For a share they are exact; for a difference they come from resampling
  the questions 10,000 times, where both sides answer the same questions.
- **The sign test** looks only at the questions on which two configurations differ.

## Run it yourself

```bash
scrag ingest                              # index data/docs
scrag eval --k 5                          # dense and hybrid search on the golden set, no model calls
scrag eval --k 5 --answers --limit 8      # the full pipeline on 8 questions (uses model quota)
scrag eval --compare 8                    # four ways to answer, side by side (uses model quota)
scrag eval --output report.json           # a report with every question
```

| Script | Measures |
| --- | --- |
| `scripts/hard_questions.py` | Search and answers on SQuAD 2.0 and MultiHop-RAG |
| `scripts/judge_benchmark.py` | The evaluator against the marks of people (RAGTruth) |
| `scripts/fault_injection.py` | Whether the pipeline notices faults that were planted on purpose. No results yet |
| `scripts/paired_bootstrap.py` | Intervals for hybrid minus dense search on the golden set |

Long runs count their requests, stop at a daily limit and continue from a checkpoint. The public datasets
are downloaded and not part of this repository. `--provider cloudflare` asks the same models on
Cloudflare Workers AI, whose free quota is separate from Groq's; one comparison never mixes the two.

### Datasets

| Dataset | Used for | Licence |
| --- | --- | --- |
| Golden set, `data/eval/golden.jsonl` | 60 questions about the 16 sample documents, 25 with exact terms and 35 paraphrased | This repository |
| [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) | Questions about single paragraphs of Wikipedia, some without an answer | CC BY-SA 4.0 |
| [MultiHop-RAG](https://github.com/yixuantt/MultiHop-RAG) | Questions that need several news articles, some without an answer | ODC-BY |
| [RAGTruth](https://github.com/ParticleMedia/RAGTruth) | Answers of language models in which people marked unsupported parts | MIT |

## Search

### Hybrid search finds more on hard questions

Measured on 2026-12-28: 500 answerable questions of SQuAD 2.0 over 1,480 passages, and 750 questions of
MultiHop-RAG over 8,021 passages.

| Evidence found in the top 5 | Dense | Hybrid | Hybrid minus dense | Keywords alone | Hybrid minus keywords |
| --- | --- | --- | --- | --- | --- |
| SQuAD 2.0 | 0.876 | **0.946** | +0.07 (+0.05 to +0.09) | 0.936 | +0.01 (-0.01 to +0.03) |
| MultiHop-RAG | 0.287 | 0.399 | +0.11 (+0.09 to +0.13) | **0.424** | -0.03 (-0.04 to -0.01) |

- **Hybrid is the default because of this.** It is clearly better than dense search on both sets.
- **The gain is the keyword half's.** Keyword search alone does as well on SQuAD 2.0 and slightly better
  on MultiHop-RAG. These questions repeat the names and dates of their articles. Whether the vectors add
  something for questions in other words than the documents' has not been measured.
- **Questions over several passages are the weak spot.** One search finds all the evidence for only 14%
  of the MultiHop-RAG questions.

### The golden set can't tell the modes apart

Measured on 2026-12-28: 16 documents, 30 passages. Recall, hit rate, MRR and nDCG are computed on
documents, not passages.

| k | Mode | Recall | Hit rate | MRR | nDCG |
| --- | --- | --- | --- | --- | --- |
| 3 | dense | 0.983 | 1.000 | 0.950 | 0.950 |
| 3 | hybrid | 0.975 | 1.000 | 0.969 | 0.958 |
| 5 | dense | 0.992 | 1.000 | 0.950 | 0.954 |
| 5 | hybrid | 0.992 | 1.000 | 0.969 | 0.967 |

At k = 5, hybrid minus dense is 0.000 for recall and +0.019 (0.000 to +0.050) for MRR, which comes from two
questions. The set is small and clean. It serves as a regression test, and the hard sets decide.

```bash
scrag eval --k 3 --output data/eval/reports/retrieval-k3.json
scrag eval --k 5 --output data/eval/reports/retrieval-k5.json
python scripts/paired_bootstrap.py data/eval/reports/retrieval-k3.json data/eval/reports/retrieval-k5.json
```

### A reranker helps one kind of question and hurts the other

Measured on 2026-12-28 on the same questions, with `ms-marco-MiniLM-L-6-v2` reordering the 20 best
candidates:

| Evidence found in the top 5 | Hybrid | Reranked | Reranked minus hybrid |
| --- | --- | --- | --- |
| SQuAD 2.0 | 0.946 | **0.966** | +0.020 (+0.004 to +0.036) |
| MultiHop-RAG | **0.399** | 0.348 | -0.051 (-0.071 to -0.031) |

It is off by default, because it costs most where search is weakest already: all the evidence is found for
7% of the MultiHop-RAG questions instead of 14%. A likely reason, not tested, is that a cross-encoder
compares each passage with the whole question, so a passage with one part of the answer drops out. It also
took 0.5 to 0.8 seconds a search on a laptop, where a search without it takes 10 to 30 ms.

### Chunks that fit the embedding model

The embedding model reads 256 tokens and ignores the rest of a passage. How many tokens 1,000 characters
are depends on the text. This share of the text would never be read (one text each, 2026-12-28):

| Text | Chunks of 1,000 characters | With a limit of 256 tokens as well |
| --- | --- | --- |
| English Markdown with code | 8% | 0% |
| German prose | 27% | 0% |
| A table with order numbers | 46% | 0% |
| Urdu prose | 66% | 0% |

### The first search is as good as that of release 0.7.7

Release 0.7.7 is the last one without a second search and without a check of single claims. Measured on
2026-12-29 with its own code and its own passages:

| Evidence found in the top 5 | 0.7.7 | Today | Today minus 0.7.7 |
| --- | --- | --- | --- |
| SQuAD 2.0 | 0.948 | 0.946 | -0.002 (-0.006 to 0.000) |
| MultiHop-RAG | 0.393 | 0.399 | +0.006 (-0.007 to +0.019) |

The token limit for chunks makes no difference in English text. What can make one comes after the first
search.

## Answers

### A second search answers more of the hard questions

Measured on 2027-01-01 on 40 questions of MultiHop-RAG, each answered in three ways:

| Configuration | Right outcomes of 40 | Answered rightly, of 30 | Declined rightly, of 10 | Evidence in the last prompt | Model calls | Tokens |
| --- | --- | --- | --- | --- | --- | --- |
| `hybrid`: one generation after a hybrid search | 25 (0.46 to 0.77) | 15 | 10 | 0.45 | 1.0 | 1,577 |
| `no_search`: the pipeline without a second search | 23 (0.41 to 0.73) | 13 | 10 | 0.42 | 2.6 | 4,346 |
| `self_correcting`: the whole pipeline | **31** (0.62 to 0.89) | **21** | 10 | **0.57** | 3.9 | 8,076 |

| The whole pipeline minus | Right outcomes | Better on | Worse on | Sign test |
| --- | --- | --- | --- | --- |
| the pipeline without a second search | +0.20 (+0.10 to +0.30) | 8 | 0 | p = 0.008 |
| one generation | +0.15 (+0.03 to +0.28) | 8 | 2 | p = 0.11 |

- **The second search is what helps.** With it, 8 more questions are answered and none is lost. The checks
  alone answer no more than one generation does.
- **Against one generation, the gain is likely, not certain.** The interval starts just above zero, and the
  sign test does not exclude chance.
- **Most of the gain is in questions about the order of events:** 7 of 10 instead of 2. Questions that
  connect facts went from 9 to 10 of 10, and comparisons stayed at 4 of 10.
- **The guardrail cost the two lost answers.** It dropped one of the two passages that a question needed.
- **No configuration gave a wrong answer.** Every miss declines or leaves the question open. So this set
  shows how many questions get an answer, not whether the checks stop wrong ones.
- **More passages may explain part of the gain.** The second search raises the evidence found from 0.45 to
  0.61 with 9 passages instead of 5. One search for as many would find 0.06 less (-0.02 to +0.14), which is
  no clear difference. Whether a larger `top_k` alone would answer as many questions was not measured.
- **The price** is about four model calls and five times the tokens of one generation.

#### How the questions were chosen

The 40 questions were drawn with a fixed seed: 10 each that connect, compare and order facts, and 10 that
the articles can't answer. That is not the dataset's mix, in which 12% have no answer, so the total
describes this sample. Every configuration answers the same questions, and where two of them send the same
prompt they get the same reply, so their answers differ only where their steps do.

#### How an answer is graded

An answer is right if it concludes what the dataset's answer says, or declines where there is none. Three
graders vote (`scripts/answer_scoring.py`), and two of them have to agree:

1. a rule that looks for the dataset's words in the answer;
2. a small model that reads the question and the answer;
3. a second small model, asked only where the first two differ.

The models are not told which configuration wrote an answer. For a yes-or-no question they are not shown
the dataset's answer either, and say which of the two the answer gives. The first two agreed on 114 of the
120 answers. The [report](../data/eval/reports/multihop.json) keeps every vote.

#### What to keep in mind

- **Right conclusions often rest on part of the evidence:** 15 of the 21 right answers of the whole
  pipeline, and 9 of the 15 of one generation.
- **Three of the eight gains are weak.** `mh1630` calls two reports consistent and says that one of them
  doesn't cover the point, `mh937` judges from one article, and `mh2509` concludes that nothing changed
  because no document mentions a change. Without these three, the whole pipeline is better on 5 questions
  and worse on 2.
- **One of the two losses can be read the other way.** `mh2481` asks whether two things are true; the
  answer denies the first and finds nothing on the second. It was graded as declined.
- **The answers were made with commit `8276fc4`,** shortly after release 0.8.0. On 3 of the 40 questions
  the model continued its answer with a copy of the passages in its prompt. That changed no grade, and
  SCRAG cuts such copies off since.

```bash
python scripts/hard_questions.py multihop --data DATA --state STATE \
  --configs hybrid,no_search,self_correcting
```

### On questions about one paragraph, a second search changes nothing

Measured on 2027-01-02 on 40 questions of SQuAD 2.0: 20 with an answer, and 20 without one that are
written to look as if they had one.

| Configuration | Right outcomes of 40 | Answered rightly, of 20 | Declined rightly, of 20 | Evidence in the last prompt | Model calls | Tokens |
| --- | --- | --- | --- | --- | --- | --- |
| `hybrid`: one generation after a hybrid search | 29 (0.56 to 0.85) | 17 | 12 | 0.95 | 1.0 | 1,104 |
| `no_search`: the pipeline without a second search | 30 (0.59 to 0.87) | 18 | 12 | 0.90 | 2.9 | 2,753 |
| `self_correcting`: the whole pipeline | 30 (0.59 to 0.87) | 18 | 12 | 0.90 | 3.4 | 3,294 |

| The whole pipeline minus | Right outcomes | Better on | Worse on | Sign test |
| --- | --- | --- | --- | --- |
| the pipeline without a second search | 0.00 (0.00 to 0.00) | 0 | 0 | p = 1 |
| one generation | +0.03 (-0.07 to +0.12) | 3 | 2 | p = 1 |

- **There was nothing left to find.** The first search already had the passage for 19 of the 20 questions
  with an answer, and the second search did not find the last one. It ran on 16 of the 40 questions, 13 of
  them without an answer.
- **The checks did not stop the wrong answers.** The whole pipeline answered 8 of the 20 questions that have
  no answer, and one of the others wrongly. The evaluator passed all nine: it found a passage for each claim
  and said that each answer gives what its question asks for.
- **These answers fit the text, but not always the question.** Asked what a flooded *ditch* still has
  visible, the model tells what the text says about a flooded *terrace*. Read by hand, four of the eight pass
  over such a difference in silence. The other four can be defended as right, although the dataset says that
  there is no answer.
- **One generation does no better.** It also answers 8 of the 20, two of them others than the pipeline.

The answers are graded as described [above](#how-an-answer-is-graded); the first two graders agreed on 114
of the 120. The [report](../data/eval/reports/squad.json) lists the questions on which the configurations
differ. Models and commit are the same as for MultiHop-RAG, but the models ran on Cloudflare Workers AI. Two of
the pipeline's wrong answers end with a copy of the passages; they are wrong for what comes before it.

```bash
python scripts/hard_questions.py squad --data DATA --state STATE --provider cloudflare \
  --configs hybrid,no_search,self_correcting
```

## The evaluator

The evaluator decides whether an answer is corrected and what the reader is told about it, so it is tested
itself. `scripts/judge_benchmark.py` shows it answers in which people marked the unsupported parts, and
compares two ways to judge with the same model:

- **claim by claim:** SCRAG's evaluator. Any unsupported claim counts as a problem.
- **one score:** a single score from 0 to 1 for the whole answer, with a problem below 0.7. This is the
  prompt and threshold of release 0.7.7.

State of 2027-01-01. The run with `gpt-oss-20b` is complete; the one with `gpt-oss-120b` has 60 of 100
answers, so its figures will still change.

| Model | Judge | Wrong answers found | Good answers doubted | Balanced accuracy | Tokens |
| --- | --- | --- | --- | --- | --- |
| `gpt-oss-120b`, the default | one score | 13 of 30 | 3 of 30 | 0.67 | 727 |
| | **claim by claim** | **26 of 30** | 3 of 30 | **0.88** | 1,512 |
| `gpt-oss-20b`, the last fallback | one score | 22 of 50 | 4 of 50 | 0.68 | 745 |
| | **claim by claim** | **31 of 50** | 8 of 50 | 0.73 | 1,357 |

| Claim by claim minus one score | Wrong answers found | Balanced accuracy |
| --- | --- | --- |
| `gpt-oss-120b` | +0.43 (+0.23 to +0.63) | +0.22 (+0.10 to +0.32) |
| `gpt-oss-20b` | +0.18 (+0.02 to +0.34) | +0.05 (-0.05 to +0.15) |

- **Claim by claim finds more wrong answers, for about twice the tokens.** With the smaller model it also
  doubts more good ones, and the overall gain is not certain.
- **Most of the gain comes from being strict, not from the list of claims.** One score with the best
  threshold for these very answers, which nobody could know in advance, finds 25 of 30 and 29 of 50. The
  remaining lead in balanced accuracy, +0.07 (-0.03 to +0.17) and +0.02 (-0.09 to +0.12), could be chance.
  What the list adds for certain is that a reader sees which claim is doubted, and the correction knows
  what to look for.
- **This is why `SCRAG_EVAL_THRESHOLD` is 1.0.** At 0.7, claim by claim would find 13 of the 30 wrong
  answers with the default model.
- **A fallback judge is a weaker one.** The smaller model misses 19 of 50 wrong answers. Each response
  names the model that judged (`judge_model`).
- **The two models can't be compared yet,** because their rows cover different numbers of answers.

What the sample is:

- 100 answers from the question-answering part of RAGTruth's test split, half of them with a marked part.
  In the dataset it is 18%, so a share of right alarms can't be carried over to real use.
- The answers were written by six models of 2023, and 49 of the 50 marked ones by Llama 2 or Mistral. SCRAG's
  own generator is not among them.
- The marks have gaps. Answer 14054 says that meat is done at 145 degrees Fahrenheit where its passage says
  150, and has no mark. Both models doubt it both ways, and it counts as a false alarm.

## Why a correction searches again

In releases before 0.8.0 the only correction was to write the answer again. A comparison of 2026-11-10 on
the sample documents, with `qwen/qwen3.8-27b` in every role, is the reason for the second search:

| Configuration, 8 questions, top 3 | Passed | Tokens | Model calls | Latency |
| --- | --- | --- | --- | --- |
| Dense search, one generation | 8 of 8 | 688 | 1.0 | 441 ms |
| Hybrid search, one generation | 8 of 8 | 696 | 1.0 | 431 ms |
| Hybrid search, guardrail, write again | 8 of 8 | 1,797 | 3.0 | 1,145 ms |
| Agent | 8 of 8 | 1,924 | 3.0 | 869 ms |

| Questions from `data/eval/hard.jsonl` | Top k | Dense | Hybrid | Write again |
| --- | --- | --- | --- | --- |
| 4 that the documents can't answer: declined | 3 | 4 of 4 | not run | 4 of 4 |
| 2 hard ones: answered | 3 | 0 of 2 | not run | 0 of 2 |
| 2 hard ones: answered | 5 | 0 of 2 | **2 of 2** | **2 of 2** |

- Writing again never changed an outcome, for 2.6 times the tokens.
- Every wrong answer lacked a passage. Finding it repaired the answer; rewriting did not.
- A single score passed every answer, including refusals of questions that had an answer. This is why the
  evaluator lists claims and names what is missing.

These samples are very small and only show the direction. The reasoning is in
[ADR 0013](decisions/0013-corrective-retrieval.md) and [ADR 0014](decisions/0014-claim-level-evaluation.md).

## Memory and speed

Embedding backends, measured on 2026-11-10 in fresh processes on Windows:

| Backend | Peak memory | Time for a query | Vectors |
| --- | --- | --- | --- |
| fastembed (ONNX) | 211 MB | 3.0 ms | identical |
| sentence-transformers (PyTorch) | 428 MB | 12.3 ms | reference |

CI runs the deployment image with 512 MB and a tenth of a CPU core. For release 0.8.3 (2026-12-28) it peaked
at 226 MB, and the image has 306 MB. CI fails above 450 MB. Behaviour under load is in
[Load testing](load-testing.md).

## Limitations

- **Small samples for answers.** 40 questions of each set show large effects only. A share of them is
  uncertain by about 15 points in each direction.
- **English only.** All question sets are in English.
- **The golden set was written by the author of the documents it asks about,** so its absolute figures are
  optimistic.
- **Models grade models.** The evaluator and two of the three graders are language models. Their error rates
  are reported where they were measured.
- **The checks can pass an answer to another question than the one asked,** if the documents support what it
  says. How well they stop other errors inside the pipeline is not known: the test with planted faults has
  no results yet.
- **Free quotas set the pace.** They allow about 100 requests a day for each model, which is why some samples
  are small and some runs are not finished.
