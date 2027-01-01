# Evaluation

SCRAG ships an offline evaluation harness (`scrag eval`) and a golden dataset
(`data/eval/golden.jsonl`). Every number on this page was measured, and the
date and setup are recorded so it can be reproduced.

## How to run it

```bash
scrag ingest                              # index data/docs
scrag eval --k 5                          # dense vs hybrid retrieval, no LLM calls
scrag eval --k 5 --answers --limit 8      # also run the full pipeline (spends LLM quota)
scrag eval --compare 8                    # compare four answer configurations (spends LLM quota)
scrag eval --output report.json           # full per-question report
```

## Methodology

- **Golden set:** 60 questions over the 16 sample documents in `data/docs`.
  - Each question is labelled with the document(s) containing its answer and
    with keywords a correct answer should contain (`answer_contains`).
  - 25 are tagged `lexical` (exact identifiers, numbers, names) and 35
    `semantic` (paraphrased concepts).
  - Questions q41 to q60 were added on 2026-11-10 to cover the weakest
    documents (chunking, free-tier deployment, hallucination, prompt
    injection, evaluation metrics, API).
  - Each new question's keywords were checked to occur in its labelled source
    text, and a test (`tests/test_evaluation.py`) checks that every label
    points to a real document.
- **Retrieval metrics** are computed at the source-document level: the top-k
  chunks are mapped to their files, keeping the first occurrence of each.
  - recall@k: share of a question's relevant documents that appear in the
    top k.
  - hit@k: share of questions with at least one relevant document in the top k.
  - MRR: mean of 1 / rank of the first relevant document.
  - nDCG@k: log-discounted gain, normalized so a perfect ranking scores 1.
- **Latency** is the mean wall time of one `retrieve()` call. It is measured
  after a warm-up call, so one-time model loading is excluded.

## Results: dense vs hybrid retrieval (2026-12-28, 60 questions)

Setup:
- 16 documents and 30 chunks (at most 1000 characters and 256 tokens, overlap 150).
- Embeddings from `all-MiniLM-L6-v2` via fastembed (ONNX).
- Hybrid mode: BM25 (k1 = 1.5, b = 0.75) fused with dense results by Reciprocal
  Rank Fusion (k = 60, candidate pool 20).
- No reranker (off by default; [measured below](#a-reranker-helps-one-kind-of-question-and-hurts-the-other-2026-12-28)).

| k | Mode | Recall@k | Hit@k | MRR | nDCG@k |
| --- | --- | --- | --- | --- | --- |
| 3 | dense | **0.983** | 1.000 | 0.950 | 0.950 |
| 3 | hybrid | 0.975 | 1.000 | **0.969** | **0.958** |
| 5 | dense | 0.992 | 1.000 | 0.950 | 0.954 |
| 5 | hybrid | 0.992 | 1.000 | **0.969** | **0.967** |

By question type at k = 5:

| Mode | Lexical recall | Lexical MRR | Semantic recall | Semantic MRR |
| --- | --- | --- | --- | --- |
| dense | 1.000 | 0.900 | 0.986 | 0.986 |
| hybrid | 1.000 | **0.927** | 0.986 | **1.000** |

A search takes a few milliseconds in both modes: 3 ms on an idle development
machine (2026-11-10). It was not measured again, because other work was running
on that machine during this run.

### How sure the difference is (paired bootstrap)

The averages say which mode scored higher, not how confident that is. Both
modes answer the same 60 questions, so the comparison is paired:
`scripts/paired_bootstrap.py` resamples the questions 10,000 times and
reports the mean per-question difference with a 95% interval. The
per-question reports it reads are committed in `data/eval/reports/`.

| Metric | Hybrid minus dense | 95% interval | Questions |
| --- | --- | --- | --- |
| Recall@3 | -0.008 | -0.025 to 0.000 | 0 better, 1 worse |
| MRR@3 | +0.019 | 0.000 to +0.050 | 2 better, 0 worse |
| nDCG@3 | +0.008 | -0.013 to +0.033 | 2 better, 1 worse |
| Recall@5 | 0.000 | 0.000 to 0.000 | 0 better, 0 worse |
| MRR@5 | +0.019 | 0.000 to +0.050 | 2 better, 0 worse |
| nDCG@5 | +0.012 | -0.004 to +0.035 | 2 better, 1 worse |

**On this set the two modes can't be told apart.** Both find a relevant
document for every question, and at k = 5 both miss one of the two documents of
q10. Hybrid puts a relevant one first a little more often, on two questions. The
set is too small and too clean to show more; on [harder
questions](#harder-question-sets-2026-12-28) hybrid is clearly
better, and it is the default `SCRAG_RETRIEVAL_MODE`.

### Why chunks have a token limit

The embedding model reads 256 tokens and ignores the rest of a longer chunk. How many
tokens 1,000 characters are depends on the text. This is the share of the characters that
the model would never read, measured on one text each (2026-12-28):

| Text | Chunks of 1,000 characters | At most 256 tokens as well |
| --- | --- | --- |
| This project's README | 8% | 0% |
| German prose | 27% | 0% |
| A table with order numbers | 46% | 0% |
| Urdu prose | 66% | 0% |

The golden set can't show what this is worth: its documents are English prose, of which
1,000 characters stay below the limit.

To regenerate the reports (the embedding backend changes latency but not the
vectors, see [Embedding backends](#embedding-backends)):

```bash
scrag eval --k 3 --output data/eval/reports/retrieval-k3.json
scrag eval --k 5 --output data/eval/reports/retrieval-k5.json
python scripts/paired_bootstrap.py data/eval/reports/retrieval-k3.json data/eval/reports/retrieval-k5.json
```

## Does the evaluator find what is wrong? (2026-12-28, in progress)

The evaluator decides whether an answer is corrected and what the reader is told about it,
so it has to be tested itself. [RAGTruth](https://github.com/ParticleMedia/RAGTruth) (MIT
licence) has answers of language models to questions over given passages, in which people
marked the parts that the passages don't support.

`scripts/judge_benchmark.py` shows the same answers to two judges that ask the same model:
- **claim by claim:** SCRAG's evaluator; a problem if any claim is unsupported (`new` in the
  reports);
- **one score:** a single score from 0 to 1 for the whole answer, and a problem below 0.7, as
  the evaluator of release 0.7.7 did it (`old`).

"One score" is the prompt, the parsing and the threshold of release 0.7.7, not that release as
it ran. Both judges ask the model of their row with low reasoning effort, as SCRAG asks these
models; release 0.7.7 sent no such setting and judged with its generator's model.

The sample is 100 answers from the question-answering part of RAGTruth's test split, each to
another question over three passages. Six models of 2023 wrote them: Llama 2 (7B, 13B and 70B),
Mistral 7B, GPT-3.5 and GPT-4. SCRAG's own generator is not among them, and 49 of the 50
answers with a marked part are by Llama 2 or Mistral, so what the judges find here is mostly
those models' errors.

Half of the sample has a marked part by design; of the 875 answers it is drawn from, 18% have
one. Precision and F1 depend on that share: a judge that flags every answer has an F1 of 0.67
here. The wrong answers found, the false alarms and balanced accuracy do not depend on it.

The yardstick is the annotators' marks, and they have gaps. Answer 14054 has no mark and says
that the meat is done at 145 degrees Fahrenheit, where its passage says 150; every run flags
it, and it counts as a false alarm.

| Model | Judge | Wrong answers found | False alarms | Precision | Recall | F1 | Tokens per answer |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `gpt-oss-120b` (the default) | one score | 4 of 12 | 2 of 11 | 0.67 | 0.33 | 0.44 | 705 |
| | **claim by claim** | **11 of 12** | 2 of 11 | 0.85 | **0.92** | **0.88** | 1,460 |
| `gpt-oss-20b` (the fallback) | one score | 6 of 24 | 2 of 24 | 0.75 | 0.25 | 0.38 | 712 |
| | **claim by claim** | **14 of 24** | 3 of 24 | 0.82 | **0.58** | **0.68** | 1,299 |

Claim by claim minus one score, with a 95% interval from a paired bootstrap:

| Model | Recall | F1 | Balanced accuracy |
| --- | --- | --- | --- |
| `gpt-oss-120b` | +0.58 (+0.33 to +0.83) | +0.44 (+0.18 to +0.76) | +0.29 (+0.11 to +0.47) |
| `gpt-oss-20b` | +0.33 (+0.12 to +0.54) | +0.31 (+0.09 to +0.54) | +0.15 (+0.02 to +0.27) |

- **Claim by claim finds more.** It costs about twice the tokens.
- **Much of the gain is the stricter limit, not the claims.** One score with the best
  threshold for these same answers, which nobody could have known before, gets a recall of 0.75
  on `gpt-oss-120b` (threshold 0.95) and 0.38 on `gpt-oss-20b` (0.9). Claim by claim is still
  ahead, but on so few answers that could be chance: +0.10 F1 (-0.05 to +0.29) and +0.20
  (-0.02 to +0.42).
- **This is why `SCRAG_EVAL_THRESHOLD` is 1.0.** With a limit of 0.7, claim by claim would
  find only 4 of the 12 wrong answers.
- **The fallback model misses 10 of the 24 wrong answers.** The response names the model
  that judged (`judge_model`).
- 23 and 48 of 100 planned answers are done. Groq's free quota ends a day's run; the script
  continues where it stopped, and the numbers here will change. Until both runs are complete,
  the rows of the two models cover different answers (the first 23 and the first 48 of one
  order), so they do not compare the models.

## Harder question sets (2026-12-28)

The golden set is small and clean. Two public sets test the search, and then the answers, where
it is difficult, with the evidence that each question needs known from the dataset:
- [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) (CC BY-SA 4.0): 500 answerable
  questions over 1,480 chunks of Wikipedia;
- [MultiHop-RAG](https://github.com/yixuantt/MultiHop-RAG) (ODC-BY): 750 questions that each
  need several of 8,021 chunks of news articles.

| Set | Evidence found at k = 5, dense | hybrid | Hybrid minus dense | keywords alone | Hybrid minus keywords |
| --- | --- | --- | --- | --- | --- |
| SQuAD 2.0 | 0.876 | **0.946** | +0.07 (+0.05 to +0.09) | 0.936 | +0.01 (-0.01 to +0.03) |
| MultiHop-RAG | 0.287 | 0.399 | +0.11 (+0.09 to +0.13) | **0.424** | -0.03 (-0.04 to -0.01) |

- **Here hybrid search is clearly better than dense search**, which the golden set can't show.
  Of the two modes that SCRAG has, this is the evidence for the default.
- **The gain is the keyword half's.** Keyword search alone, which SCRAG does not offer as a
  mode, finds as much as hybrid search on SQuAD 2.0 and a little more on MultiHop-RAG. These
  questions repeat the names and dates of their articles, and there the dense half adds
  nothing. Whether it adds something for questions in other words than the documents' has not
  been measured: the golden set can't tell the modes apart, and these two sets don't ask so.
- **Questions that need several passages are the weak spot.** One search finds all the evidence
  for only 14% of the MultiHop-RAG questions. A second search finds more of it and
  [answers more of them](#a-second-search-answers-more-of-the-hard-questions-2027-01-01).

The datasets are downloaded by `scripts/eval_data.py` and are not part of this repository.

Measuring answers takes several model calls per question. `scripts/hard_questions.py` counts them
and stops at a limit per day, and a later run continues there. With `--provider cloudflare` it asks
the same models on Cloudflare Workers AI, whose free allowance is separate from Groq's
(`CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN` in `.env`). One comparison never mixes the two.

The answers are measured on 40 questions of each set, drawn with a fixed seed. For SQuAD 2.0 these
are 20 that a paragraph answers and 20 that none does, each about another paragraph. For
MultiHop-RAG they are 10 each that connect, compare or order facts from several articles, and 10
that the articles can't answer. That is not the datasets' mix (12% of MultiHop-RAG can't be
answered), so a score over all 40 describes the sample, and the report gives the outcome for each
kind beside it. Every configuration answers the same questions, and where two of them send the same
prompt they get the same reply, so their answers differ only where their steps do.

The main figure is the share of questions that are answered rightly or, where the documents have no
answer, rightly declined. It is compared between the whole pipeline and the pipeline without a
second search, and between the whole pipeline and one generation after a hybrid search. With 40
questions a share is a rough figure, so the report gives its count and exact interval. For a
difference it gives an interval from resampling the questions of each kind, the number of questions
on which the two configurations differ in each direction, and an exact sign test on those.

An answer counts as right if it concludes what the dataset's answer says. Three graders decide
that (`scripts/answer_scoring.py`): a rule that looks for the dataset's words in the answer, and
two small models that read the question and the answer, and are not told which configuration
wrote it. Where the dataset's answer is yes or no, a model is not shown it and says which of the
two the answer gives, if either; otherwise it compares the answer with the dataset's. The second
model is asked where the rule and the first one differ. The grade is the one that two of the
three give, and an answer without such a grade counts as wrong. The words alone are not enough:
"the focus has not changed" answers a yes-or-no question without a "no", and "the documents
contain no information" has one without answering. A model that is shown a "yes" is not enough
either: it finds one in an answer that only reports facts on the subject. The report keeps every
vote, lists the answers that the word rule alone grades otherwise, and names beside each interval
the questions on which the two configurations differ.

### A second search answers more of the hard questions (2027-01-01)

MultiHop-RAG, 40 questions, each answered in three ways. In brackets the 95% interval:

| Configuration | Right outcomes of 40 | Of 30 with an answer, answered rightly | Of 10 without, declined | Evidence in the last prompt | Model calls | Tokens |
| --- | --- | --- | --- | --- | --- | --- |
| One generation after a hybrid search (`hybrid`) | 25 (0.46 to 0.77) | 15 | 10 | 0.45 | 1.0 | 1,577 |
| The pipeline without a second search (`no_search`) | 23 (0.41 to 0.73) | 13 | 10 | 0.42 | 2.6 | 4,346 |
| The whole pipeline (`self_correcting`) | **31** (0.62 to 0.89) | **21** | 10 | **0.57** | 3.9 | 8,076 |

| The whole pipeline minus | Right outcomes | Better on | Worse on | Sign test |
| --- | --- | --- | --- | --- |
| the pipeline without a second search | +0.20 (+0.10 to +0.30) | 8 | 0 | p = 0.008 |
| one generation | +0.15 (+0.03 to +0.28) | 8 | 2 | p = 0.11 |

- **The second search is what helps.** With it, 8 more questions are answered and none is lost.
  The checks alone answer no more than one generation does (23 against 25). That is why the
  second search is on by default.
- **Against one generation the gain is likely, not certain.** The interval starts just above
  zero, and the sign test on the 10 questions that differ does not exclude chance.
- **Most of the gain is in questions about the order of events:** 7 of 10 instead of 2. Questions
  that connect facts went from 9 to 10 of 10. Comparisons stayed at 4 of 10: two gained, two lost.
- **The guardrail cost the two lost answers.** One search had found both passages that the
  question needs, and the guardrail dropped one of them.
- **No configuration gave a wrong answer.** Every miss declines the question or leaves it open. So
  this set shows how many questions get an answer, and not whether the checks stop wrong ones.
- **More passages may explain part of the gain.** The second search raises the share of the
  evidence that is found from 0.45 to 0.61, with 9 passages for a question instead of 5. One
  search for as many passages would find 0.06 less than that (-0.02 to +0.14), which is no clear
  difference. Whether a larger `top_k` alone would answer as many questions was not measured.
- **It has a price:** about four model calls and five times the tokens of one generation.

**What "right" means here.** An answer is graded by its conclusion. 15 of the 21 right answers of
the whole pipeline, and 9 of the 15 of one generation, had only part of the evidence that the
dataset names. The questions that decide the comparison are few, so they are worth reading:
- Three of the eight gains are weak. `mh1630` calls two reports consistent and says itself that
  one of them doesn't cover the point, `mh937` judges from one article, and `mh2509` concludes
  that nothing changed because the documents mention no change. The evaluator scored the first
  and the last below its threshold, so SCRAG shows them as not fully supported. Without these
  three, the whole pipeline is better on 5 questions and worse on 2.
- One of the two losses can be read the other way. `mh2481` asks whether two things are true, and
  the answer denies the first and finds nothing on the second. It was graded as declined.

The word rule and the first grader agreed on 114 of the 120 answers, and the second grader decided
the other 6. The answers were made with commit `8276fc4`, shortly after release 0.8.0; the
releases up to 0.8.3 changed no step of this pipeline. On 3 of the 40 questions the model went on
after its answer with a copy of the passages from the prompt. That changed no grade, and SCRAG now
cuts such copies off. The same test on SQuAD 2.0 has not been finished.

```bash
python scripts/hard_questions.py multihop --data DATA --state STATE \
  --configs hybrid,no_search,self_correcting
```

### Compared with release 0.7.7 (2026-12-29)

Release 0.7.7 is the last one without a second search and without a check of single claims, so
a comparison with it shows what those are worth. This is its search over its own chunks (1,000
characters each, whatever the embedding model can read) on the same questions:

| Set | Evidence found at k = 5, 0.7.7 | SCRAG today | Today minus 0.7.7 |
| --- | --- | --- | --- |
| SQuAD 2.0 | 0.948 | 0.946 | -0.002 (-0.006 to 0.000) |
| MultiHop-RAG | 0.393 | 0.399 | +0.006 (-0.007 to +0.019) |

- **No difference was found in the first search.** Chunks that end at a word and fit the
  embedding model don't find more in English text. What can make a difference comes after it: the second
  search, the check of single claims, the prompts and the judge.
- Whether the answers are better than those of 0.7.7 has not been measured yet. The same script
  can do it (`--configs self_correcting,0.7.7`), with the whole release: its prompts, models and
  chunks.

```bash
mkdir OLD && git archive v0.7.7 src | tar -x -C OLD
python scripts/hard_questions.py multihop --questions 1000 --data DATA --state STATE \
  --earlier OLD --retrieval-only --output data/eval/reports/multihop-retrieval-0.7.7.json
```

### A reranker helps one kind of question and hurts the other (2026-12-28)

SCRAG can put the 20 best candidates of a search in a new order with a cross-encoder
(`SCRAG_RERANK_MODEL`). On the same questions as above, with `ms-marco-MiniLM-L-6-v2`:

| Set | Evidence found at k = 5, hybrid | reranked | Reranked minus hybrid |
| --- | --- | --- | --- |
| SQuAD 2.0 | 0.946 | **0.966** | +0.020 (+0.004 to +0.036) |
| MultiHop-RAG | **0.399** | 0.348 | -0.051 (-0.071 to -0.031) |

- **It stays off by default.** It finds slightly more for questions with one fact, and clearly
  less for questions that need several passages, which are the weak spot already. All the
  evidence is found for 7% of those instead of 14%.
- A likely reason, not tested: a cross-encoder rates each passage against the whole question, so
  passages that hold only one part of the answer drop out.
- It took 0.5 to 0.8 seconds per search on a laptop with other work on it (without it: 10 to
  30 ms). The demo has a tenth of a CPU core.

```bash
SCRAG_RERANK_MODEL=Xenova/ms-marco-MiniLM-L-6-v2 \
  python scripts/hard_questions.py multihop --questions 1000 --data DATA --state STATE \
  --retrieval-only
```

## Why a correction searches again (2026-11-10)

**These answers come from releases before 0.8.0**, whose only correction was to write the
answer again: no second search, no check of single claims, and one model for every role. They
are the reason for the second search
([ADR 0013](decisions/0013-corrective-retrieval.md)). The present pipeline was measured on
[harder questions](#a-second-search-answers-more-of-the-hard-questions-2027-01-01) instead.

```bash
scrag eval --no-retrieval --compare 8 --answer-top-k 3        # the four configurations
scrag eval --golden data/eval/hard.jsonl --no-retrieval \
  --compare 6 --configs baseline,self_correcting               # hard and unanswerable questions
```

**The four configurations.** All use `qwen/qwen3.8-27b` on Groq's free tier
for every role:

| Configuration | What it does |
| --- | --- |
| `baseline` | dense retrieval, one generation |
| `hybrid` | hybrid retrieval, one generation |
| `self_correcting` | hybrid retrieval, guardrail, then evaluate and write again |
| `agent` | plan, tools, write, verify |

**How each answer is measured:**
- **Judge score:** graded once by the same judge call (the evaluator model,
  against the context that configuration used).
- **Pass rate:** the share of answers with a judge score of at least 0.7.
- **Keyword coverage:** the share of the golden `answer_contains` keywords
  present in the answer. It is the model-independent signal.
- **Tokens and calls:** the configuration's own LLM usage. The judge's tokens
  are measured separately.
- **Latency:** mean wall time per answer.
- **Pacing:** runs stayed under 6,000 tokens per minute (Groq's limit for this
  model is 8,000).

### Answerable questions (8 questions, top_k = 3)

A stratified sample of the golden set: q01, q05, q11, q16, q28, q34, q41 and
q47, four lexical and four semantic. The run used 63.7k tokens in total.

| Configuration | Judge score | Pass rate | Keyword coverage | Tokens per answer | LLM calls | Latency |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | 1.000 | 8/8 | 1.000 | 688 | 1.0 | 441 ms |
| hybrid | 1.000 | 8/8 | 1.000 | 696 | 1.0 | 431 ms |
| self-correcting | 1.000 | 8/8 | 1.000 | 1,797 | 3.0 | 1,145 ms |
| agent | 1.000 | 8/8 | 1.000 | 1,924 | 3.0 | 869 ms |

### Hard and unanswerable questions (`data/eval/hard.jsonl`)

- **h01 and h02:** two golden questions that were hard for the search (q35 and
  q36).
- **h03 to h06:** questions the corpus cannot answer, including traps the
  model could answer from its training data: the year of the RRF paper and
  the capital of Australia. The right answer is to decline.

| Question set | top_k | baseline (dense) | hybrid | self-correcting |
| --- | --- | --- | --- | --- |
| Unanswerable (4): declined | 3 | 4/4 | not run | 4/4 |
| Hard (2): answered correctly | 3 | 0/2 (declined) | not run | 0/2 (declined) |
| Hard (2): answered correctly | 5 | 0/2 | **2/2** | **2/2** |

### What this shows

1. **On this corpus, writing again never changed an outcome.**
   - In every measured case the first attempt passed.
   - It costs about 2.6 times the tokens and latency of single-shot hybrid
     answering.
   - Its value here is a checked grounding status, not better answers.
   - The sample corpus is small and clean. Noisy, contradictory or adversarial
     corpora are where correction should matter, and they are untested here.
2. **Retrieval is the bottleneck.** Every wrong answer measured was a missing
   chunk, not a bad generation.
   - Hybrid retrieval at k = 5 fixed both hard questions; neither writing again
     nor dense retrieval did.
   - This is why a correction looks for the missing passage first, and why the
     demo's `top_k` is 5. That costs about 40% more tokens per answer than 3.
3. **The model declines instead of hallucinating.** Under the "say you are
   not sure" instruction, it declined all four unanswerable questions in both
   configurations, including the traps.
4. **One score from a judge is not a quality measure.**
   - It scored every answer 1.00, including correct refusals to answer
     questions that were answerable.
   - It measures faithfulness to the context, not completeness.
   - It came from the same model as the answer.
   - Keyword coverage and abstention decided every comparison above.
   - This is why SCRAG's evaluator is another model, lists the claims, and says
     what the answer lacks
     ([ADR 0014](decisions/0014-claim-level-evaluation.md)).

These samples are small (8, 6, 2 and 2 questions), so the numbers are
indicative. The harness (`scrag eval --compare N`) is there to run larger or
harder sets as quota allows.

## Embedding backends

Measured on 2026-11-10, embedding 32 texts and then running 20 single-query
embeddings, each backend in a fresh process. Memory is the peak working set on
Windows.

| Backend | Peak memory | Per-query time | Vector agreement |
| --- | --- | --- | --- |
| fastembed (ONNX) | 211 MB | 3.0 ms | identical (cosine 1.00000 on every text) |
| sentence-transformers (torch) | 428 MB | 12.3 ms | reference |

This is why the deployment image uses fastembed
([ADR 0001](decisions/0001-fastembed-deployment-embedder.md)).

The CI `container` job runs the real deployment image on Linux under the free
tier's limits (`--memory=512m --cpus=0.1`). It smoke-tests the image, sends 15
retrieval requests, and reads the cgroup counters. For release 0.8.3 (2026-12-28,
GitHub Actions run 52352155905):

| Metric | Value |
| --- | --- |
| Peak memory | 226 MB of 512 MB |
| Memory after load | 205 MB |
| OOM killed | false |
| Image size | 306 MB |

## Recorded demo answers

`scripts/record_samples.py` ran the full pipeline live for the 8 demo sample
questions on 2026-12-28:
- generator and guardrail `qwen/qwen3.8-27b`, evaluator `openai/gpt-oss-120b`;
- retrieval: hybrid, top_k = 5.

All 8 runs passed on the first attempt: 32 claims, each with a passage that
supports it. So these recordings don't exercise self-correction. Live queries
show every draft and every search whenever a correction happens.

## Limitations

- The corpus and golden set are small and were written by the same author,
  which makes the absolute numbers optimistic. The comparison between modes
  on identical data is what matters.
- The evaluator is an LLM judge. Its scores are heuristic signals. It is another
  model than the generator, unless a fallback has to answer.
- Answer-level evaluation (`--answers`) was not run on the full golden set,
  because it would not fit in a day: the 8-question sample above used 63.7k
  tokens over its four configurations, so all 60 questions would need about
  480k, and Groq publishes 200K a day for one model. Run it in slices with
  `--limit`.
