"""Self-correction where retrieval is hard: SQuAD 2.0 and MultiHop-RAG.

The sample documents are too easy to tell configurations apart (docs/evaluation.md). These
questions have thousands of distracting passages, need several documents, or can't be
answered at all (``eval_data.py`` names the sources and licences). Four configurations
answer the same questions:

* ``hybrid``: hybrid retrieval and one generation, without any check.
* ``no_search``: the pipeline with SCRAG_MAX_CORRECTIVE_SEARCHES=0.
* ``self_correcting``: the whole pipeline.
* ``agent``: plan, tools, write, verify.

Right means that the answer concludes what the dataset's answer says. A word rule and one or
two small models decide that together, from the question, the dataset's answer and the answer
alone; they are not told which configuration wrote it (``answer_scoring.py``). An answer to
an unanswerable question is wrong; declining it is right.
"Evidence" is the passage with the answer, or the sentences that the question rests on.

``0.7.7`` is a fifth one: the last release before the pipeline could search again and check
single claims, as it was, with its own chunks and models. It needs --earlier, the source of
that release (``earlier_release.py``).

    python scripts/eval_data.py DATA
    python scripts/hard_questions.py squad --data DATA --state STATE --retrieval-only
    python scripts/hard_questions.py squad --data DATA --state STATE --questions 40

With all four configurations a question takes about 6 requests to the generator's model and
4 to the evaluator's; ``0.7.7`` takes 3 to 5 more to the generator's. The same prompt is asked
only once, so configurations that do the same share the reply. Grading takes one request to
the first grader for each different answer, and one to the second where the word rule and
the first grader differ. Repeat the command to continue.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from collections.abc import Callable
from functools import partial
from math import comb
from pathlib import Path
from statistics import fmean
from typing import Any

import earlier_release
from answer_scoring import (
    GRADER_EFFORT,
    GRADERS,
    GRADES,
    UNCLEAR,
    WORDS,
    Grader,
    Retrieve,
    evidence_recall,
    measure,
)
from eval_common import (
    REPORTS,
    RUNS,
    add_run_options,
    difference,
    finish,
    guarded,
    open_client,
    open_container,
    open_graders,
    provider_settings,
    run_settings,
    share,
    text,
)
from eval_data import DATASETS, QUESTION_SETS, Question
from paired_bootstrap import interval, interval_of

from scrag import evaluation_compare
from scrag.container import Container, build_retriever
from scrag.evaluation_compare import Answered, answer_setup, answer_with
from scrag.evaluation_runs import Checkpoint, Row, asking_through, code_fingerprint, work_through
from scrag.models import RetrievedChunk
from scrag.reranker import without_reranking
from scrag.retriever import SupportsRetrieve
from scrag.sparse import BM25Index
from scrag.vectorstore.base import VectorStore

CONFIGS = ("hybrid", "no_search", "self_correcting", "agent")
EARLIER = earlier_release.RELEASE  # on request; its source is pinned, so the name says it all
COMPARED = (
    ("self_correcting", "hybrid"),
    ("self_correcting", "no_search"),
    ("agent", "self_correcting"),
    ("self_correcting", EARLIER),
)
# Settings that decide an answer or its evidence, and are not in answer_setup's list.
_DECIDING = (
    "retrieval_mode",
    "hybrid_candidate_pool",
    "rrf_k",
    "chunk_size",
    "chunk_overlap",
    "embedding_model",
    "guardrail_mode",
    "max_self_correct_steps",
    "generator_max_tokens",
    "evaluator_max_tokens",
    "llm_reasoning_effort",
)


# --- summary -------------------------------------------------------------------------------
def _scores(rows: list[Row]) -> dict[str, float | None]:
    answerable = [row for row in rows if row["kind"] != "unanswerable"]
    unanswerable = [row for row in rows if row["kind"] == "unanswerable"]
    given = [row for row in rows if not row["refused"]]
    right = sum(row["right"] for row in rows)
    refused = sum(row["refused"] for row in unanswerable)
    return {
        "right_or_rightly_refused": share(right + refused, len(rows)),
        "coverage": share(sum(not row["refused"] for row in answerable), len(answerable)),
        "right_among_given": share(right, len(given)),
        "right_refusals": share(refused, len(unanswerable)),
    }


SCORES = ("right_or_rightly_refused", "coverage", "right_among_given", "right_refusals")


def _mean(rows: list[Row], name: str) -> float | None:
    values = [row[name] for row in rows if row.get(name) is not None]
    return round(fmean(values), 4) if values else None


def _gain(name: str, pairs: list[tuple[Row, Row]]) -> float | None:
    one, other = (_scores([pair[n] for pair in pairs])[name] for n in (0, 1))
    return None if one is None or other is None else one - other


def _unanswerable(row: Row) -> bool:
    return bool(row["kind"] == "unanswerable")


# The scores that are a share of questions: what one row counts for it, None if it is not
# among them. (Of the answers that were given, each configuration has its own.)
_COUNTED: dict[str, Callable[[Row], bool | None]] = {
    "right_or_rightly_refused": lambda row: (
        bool(row["right"]) or (bool(row["refused"]) and _unanswerable(row))
    ),
    "coverage": lambda row: None if _unanswerable(row) else not row["refused"],
    "right_refusals": lambda row: bool(row["refused"]) if _unanswerable(row) else None,
}


def _differing(name: str, pairs: list[tuple[Row, Row]]) -> dict[str, Any]:
    """On which questions the first configuration does better, and worse. An interval alone
    hides that: with no such question it is [0, 0], which reads as certainty. A difference
    rests on these answers alone, so they are the ones to read."""
    counted = _COUNTED.get(name)
    if counted is None:
        return {}
    values = [(one["id"], counted(one), counted(other)) for one, other in pairs]
    better = [question for question, one, other in values if one and other is False]
    worse = [question for question, one, other in values if other and one is False]
    return {
        "better": len(better),
        "worse": len(worse),
        "sign_test_p": _sign_test(len(better), len(worse)),
        "better_on": better,
        "worse_on": worse,
    }


def _sign_test(better: int, worse: int) -> float:
    """Exact and two-sided: how likely a split at least this uneven is, if neither is better."""
    differing = better + worse
    tail = sum(comb(differing, n) for n in range(min(better, worse) + 1))
    return round(min(1.0, 2 * tail / 2**differing), 4)


def _grades(rows: list[Row]) -> dict[str, dict[str, int]]:
    """How many answers got each grade. Without a reference none can be correct."""
    found = {}
    for name, unanswerable, grades in (
        ("answerable", False, GRADES),
        ("unanswerable", True, GRADES[1:]),
    ):
        counts = Counter(row["grade"] for row in rows if _unanswerable(row) == unanswerable)
        found[name] = {grade: counts[grade] for grade in (*grades, UNCLEAR)}
    return found


def _grading(rows: list[Row]) -> dict[str, Any]:
    """How the grades came about, and which answers the word rule alone grades otherwise."""
    asked = Counter(len(row["graded_by"]) - 1 for row in rows)  # models, beside the word rule
    return {
        "answers": len(rows),
        "word_rule_and_first_grader_agree": sum(
            1 for row in rows if len(row["graded_by"]) == 2 and row["grade"] != UNCLEAR
        ),
        "second_grader_asked": sum(count for models, count in asked.items() if models > 1),
        UNCLEAR: sum(row["grade"] == UNCLEAR for row in rows),
        "graded_otherwise_by_the_word_rule": [
            [row["id"], row["config"], row["graded_by"][WORDS], row["grade"]]
            for row in rows
            if row["graded_by"][WORDS] != row["grade"]
        ],
    }


def _paired(deltas: list[float]) -> dict[str, Any]:
    return {
        "difference": round(fmean(deltas), 4),
        "interval_95": [round(bound, 4) for bound in interval(deltas)],
    }


def summarize(rows: list[Row], configs: list[str]) -> dict[str, Any]:
    """Only questions that every configuration answered, so all have the same ones."""
    by_question: dict[str, dict[str, Row]] = {}
    for row in rows:
        if "error" not in row:
            by_question.setdefault(row["id"], {})[row["config"]] = row
    complete = [found for found in by_question.values() if len(found) == len(configs)]
    summary: dict[str, Any] = {"questions": len(complete), "configs": {}, "differences": {}}
    if not complete:
        return summary
    first = [found[configs[0]] for found in complete]
    summary["unanswerable"] = sum(map(_unanswerable, first))
    for config in configs:
        own = [found[config] for found in complete]
        summary["configs"][config] = {
            **_scores(own),
            "grades": _grades(own),
            **{
                name: _mean(own, name)
                for name in (
                    "evidence_first",
                    "evidence_found",
                    "evidence_used",
                    "passages",
                    "searches",
                    "attempts",
                    "requests",
                    "tokens",
                )
            },
        }
    summary["grading"] = _grading([found[config] for found in complete for config in configs])
    for config, other in COMPARED:
        if config not in configs or other not in configs:
            continue
        pairs = [(found[config], found[other]) for found in complete]
        strata = [
            group
            for kind in (True, False)
            if (group := [pair for pair in pairs if _unanswerable(pair[0]) == kind])
        ]
        entry = {}
        for name in SCORES:
            value = _gain(name, pairs)
            found_interval = interval_of(partial(_gain, name), strata)
            entry[name] = {
                "difference": None if value is None else round(value, 4),
                "interval_95": found_interval and [round(b, 4) for b in found_interval],
                **_differing(name, pairs),
            }
        summary["differences"][f"{config} - {other}"] = entry
    if "self_correcting" in configs:
        searched = [
            row
            for found in complete
            if (row := found["self_correcting"])["evidence_first"] is not None
        ]
        if searched:
            summary["evidence_by_corrective_search"] = {
                "questions": len(searched),
                **_paired([row["evidence_found"] - row["evidence_first"] for row in searched]),
                # What its new queries add: against the first search with as many passages.
                "passages": round(fmean(row["passages"] for row in searched), 2),
                "minus_same_budget": _paired(
                    [row["evidence_found"] - row["evidence_same_budget"] for row in searched]
                ),
            }
    return summary


def tell(row: Row) -> None:
    if "error" in row:
        found = f"ERROR {row['error']}"
    else:
        words = row["graded_by"][WORDS]
        grade = row["grade"] if words == row["grade"] else f"{row['grade']} (words: {words})"
        found = (
            f"{grade:<9} evidence {text(row['evidence_first'])} -> "
            f"{text(row['evidence_found'])}, {row['requests']} requests, {row['tokens']} tokens"
        )
    print(f"  {row['id']} {row['kind']:<12} {row['config']:<15} {found}", flush=True)


def _compared(name: str, entry: dict[str, Any]) -> str:
    """ "overall +0.09 [-0.18, +0.36] (2 better, 1 worse)" """
    counts = f" ({entry['better']} better, {entry['worse']} worse)" if "better" in entry else ""
    return f"{name} {difference(entry)}{counts}"


def show(report: dict[str, Any]) -> None:
    print(
        f"{report['dataset']['title']}: {report['questions']} of {report['planned_questions']} "
        f"questions, {report.get('unanswerable', 0)} unanswerable"
    )
    head = ("overall", "coverage", "of given", "refusals", "ev. 1st", "ev. all", "ev. used")
    print(f"{'config':<16} " + " ".join(f"{name:>8}" for name in (*head, "requests")))
    names = (*SCORES, "evidence_first", "evidence_found", "evidence_used", "requests")
    for config, row in report["configs"].items():
        print(f"{config:<16} " + " ".join(f"{text(row[name]):>8}" for name in names))
    for config, row in report["configs"].items():
        counts = "; ".join(
            f"{kind} " + ", ".join(f"{count} {grade}" for grade, count in grades.items())
            for kind, grades in row["grades"].items()
        )
        print(f"{config}: {counts}")
    if grading := report.get("grading"):
        print(
            f"grading: {grading['answers']} answers, the word rule and the first grader agree "
            f"on {grading['word_rule_and_first_grader_agree']}, {grading[UNCLEAR]} unclear"
        )
    for name, entry in report["differences"].items():
        print(f"{name}: " + ", ".join(_compared(s, entry[s]) for s in SCORES))
    if found := report.get("evidence_by_corrective_search"):
        print(
            f"evidence found by the corrective search: {difference(found)}; against the first "
            f"search with as many passages ({found['passages']}): "
            f"{difference(found['minus_same_budget'])}"
        )


# --- retrieval alone -----------------------------------------------------------------------
class Keywords:
    """The keyword half of hybrid retrieval alone. The application has no such mode: it is
    measured to say how much of the gain of hybrid over dense retrieval the keywords give."""

    mode = "keywords"

    def __init__(self, store: VectorStore) -> None:
        _, _, self._chunks = store.versioned_snapshot()
        self._index = BM25Index([chunk.text for chunk in self._chunks])

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        return [
            RetrievedChunk(chunk=self._chunks[at], score=0.0, keyword_score=score)
            for at, score in self._index.top(query, top_k or len(self._chunks))
        ]


def retrieval_report(
    container: Container,
    questions: list[Question],
    top_k: int,
    earlier: earlier_release.EarlierRelease | None = None,
) -> dict[str, Any]:
    """Evidence recall of the first search. Without a model, so on as many as you like.
    With SCRAG_RERANK_MODEL set, hybrid retrieval is measured with and without it. Keyword
    search alone is measured beside them, as the control for what the fusion adds."""
    questions = [question for question in questions if question.answerable]
    recall: dict[str, list[float]] = {}
    seconds: dict[str, float] = {}

    def run(name: str, retriever: SupportsRetrieve) -> None:
        start = time.perf_counter()
        recall[name] = [
            evidence_recall(retriever.retrieve(q.question, top_k), q) or 0.0 for q in questions
        ]
        seconds[name] = (time.perf_counter() - start) / max(1, len(questions))

    def gain(name: str, other: str) -> Row:
        deltas = [a - b for a, b in zip(recall[name], recall[other], strict=True)]
        return {
            "difference": round(fmean(deltas), 4),
            "interval_95": [round(bound, 4) for bound in interval(deltas)],
        }

    for mode in ("dense", "hybrid"):
        found = build_retriever(
            container.settings, container.embedder, container.store, mode, container.reranker
        )
        run(mode, without_reranking(found))
        if mode == "hybrid" and container.reranker is not None:
            run("reranked", found)
    run("keywords", Keywords(container.store))
    before: Row = {}
    if earlier is not None:
        run(EARLIER, earlier.container.retriever)
        before = {
            f"all_evidence_found_by_{EARLIER}": share(
                sum(value == 1 for value in recall[EARLIER]), len(questions)
            ),
            f"hybrid_minus_{EARLIER}": gain("hybrid", EARLIER),
            "earlier": earlier.about(),
        }
    reranked: Row = {}
    if "reranked" in recall:
        reranked = {
            "rerank_model": container.settings.rerank_model,
            "rerank_candidates": container.settings.rerank_candidates,
            "all_evidence_found_by_reranked": share(
                sum(value == 1 for value in recall["reranked"]), len(questions)
            ),
            "reranked_minus_hybrid": gain("reranked", "hybrid"),
            "seconds_per_question": {name: round(value, 3) for name, value in seconds.items()},
        }
    return {
        "questions": len(questions),
        "chunks": len(container.store),
        **{f"{mode}_evidence_recall": round(fmean(values), 4) for mode, values in recall.items()},
        "all_evidence_found_by_hybrid": share(
            sum(value == 1 for value in recall["hybrid"]), len(questions)
        ),
        "hybrid_minus_dense": gain("hybrid", "dense"),
        "hybrid_minus_keywords": gain("hybrid", "keywords"),
        **before,
        **reranked,
    }


def show_retrieval(report: dict[str, Any]) -> None:
    print(
        f"{report['dataset']['title']}: evidence recall at {report['top_k']} on "
        f"{report['questions']} answerable questions, {report['chunks']} chunks\n"
        f"dense {text(report['dense_evidence_recall'], '.3f')}, "
        f"hybrid {text(report['hybrid_evidence_recall'], '.3f')} "
        f"(all of it: {text(report['all_evidence_found_by_hybrid'], '.3f')}), "
        f"hybrid - dense {difference(report['hybrid_minus_dense'])}\n"
        f"keywords alone {text(report['keywords_evidence_recall'], '.3f')}, "
        f"hybrid - keywords {difference(report['hybrid_minus_keywords'])}"
    )
    if "earlier" in report:
        print(
            f"{EARLIER} {text(report[f'{EARLIER}_evidence_recall'], '.3f')} "
            f"(all of it: {text(report[f'all_evidence_found_by_{EARLIER}'], '.3f')}) with "
            f"{report['earlier']['chunks']} chunks, "
            f"hybrid - {EARLIER} {difference(report[f'hybrid_minus_{EARLIER}'])}"
        )
    if "reranked_minus_hybrid" in report:
        print(
            f"hybrid reranked by {report['rerank_model']} "
            f"{text(report['reranked_evidence_recall'], '.3f')} "
            f"(all of it: {text(report['all_evidence_found_by_reranked'], '.3f')}), "
            f"reranked - hybrid {difference(report['reranked_minus_hybrid'])}, "
            f"seconds per question {report['seconds_per_question']}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("dataset", choices=sorted(QUESTION_SETS))
    parser.add_argument("--data", type=Path, required=True, help="directory of eval_data.py")
    parser.add_argument("--questions", type=int, default=40)
    parser.add_argument("--configs", default=",".join(CONFIGS))
    parser.add_argument(
        "--earlier", type=Path, metavar="DIR", help=f"source of {EARLIER}, for this configuration"
    )
    parser.add_argument(
        "--retrieval-only", action="store_true", help="no model calls: evidence recall only"
    )
    parser.add_argument(
        "--provider",
        choices=["cloudflare"],
        help="ask the same models there, with CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN from "
        "the environment or .env (default: the configured provider). Give it a --state and a "
        "--checkpoint of its own: replies of two providers must not mix",
    )
    parser.add_argument(
        "--grading-state",
        type=Path,
        metavar="DIR",
        help="where the graders' requests are counted (default: --state). The graders are always "
        "asked at the configured provider, so evaluations that run at the same time need the "
        "same directory here to stay under the graders' limits together",
    )
    add_run_options(parser)
    args = parser.parse_args()
    configs = args.configs.split(",")
    if not set(configs) <= {*CONFIGS, EARLIER}:
        parser.error(f"--configs must be a subset of {','.join((*CONFIGS, EARLIER))}")
    if EARLIER in configs and args.earlier is None:
        parser.error(f"the configuration {EARLIER} needs --earlier")

    settings = run_settings(
        index_dir=args.state / f"index-{args.dataset}", **provider_settings(args.provider)
    )
    questions = QUESTION_SETS[args.dataset](args.data, args.questions, args.seed)
    models = {settings.generator_model, settings.guardrail_model, settings.evaluator_model}
    earlier = None
    if args.earlier is not None:
        earlier = earlier_release.EarlierRelease(
            earlier_release.load(args.earlier),
            args.state / f"index-{args.dataset}-{EARLIER}",
            settings,
        )
        models |= earlier.models
    if models & set(GRADERS):
        parser.error("a grading model must not be one of the models that answer")
    client = open_client(args, settings, models, args.dataset)
    container = open_container(settings, client, questions.documents)
    if earlier is not None:
        replies = args.state / f"replies-{args.dataset}-{EARLIER}.jsonl"
        earlier.open(questions.documents, client, replies)
    about = {"dataset": DATASETS[args.dataset].about(), "seed": args.seed}
    if args.provider:
        about["provider"] = args.provider
    if args.retrieval_only:
        report = {
            **about,
            "top_k": settings.top_k,
            "embedding_model": settings.embedding_model,
            "stopped": None,
            **retrieval_report(container, questions.questions, settings.top_k, earlier),
        }
        path = args.output or REPORTS / f"{args.dataset}-retrieval.json"
        return finish(report, path, show_retrieval)

    pipeline = container.pipeline
    assert pipeline is not None and container.agent is not None

    def answering(config: str) -> Callable[[str], Answered]:
        if config == EARLIER:
            assert earlier is not None
            return partial(earlier.answer, top_k=settings.top_k)
        return partial(answer_with, container, config, top_k=settings.top_k)

    def first_search(config: str) -> Retrieve | None:
        """Of the one configuration that can search again: the search it starts with."""
        return pipeline.retriever.retrieve if config == "self_correcting" else None

    grader = Grader(open_graders(args, args.dataset, GRADERS, GRADER_EFFORT))
    setup = {
        "benchmark": args.dataset,
        **about,
        **answer_setup(container, settings.top_k),
        "settings": {name: getattr(settings, name) for name in _DECIDING},
        "graders": {"models": list(GRADERS), "reasoning_effort": GRADER_EFFORT},
        # The source of what decides a row: the grading, the questions and the answering.
        "scoring": code_fingerprint(
            sys.modules[measure.__module__], sys.modules[Question.__module__], evaluation_compare
        ),
    }
    checkpoint = Checkpoint(
        args.checkpoint or RUNS / f"{args.dataset}.jsonl", setup, ("id", "config")
    )
    with asking_through(client, pipeline, container.agent):
        progress = work_through(
            (
                (
                    {"id": question.id, "kind": question.kind, "config": config},
                    partial(
                        measure,
                        answering(config),
                        question,
                        grader,
                        first_search(config),
                        first_search=config != "agent",
                    ),
                )
                for question in questions.questions
                for config in configs
            ),
            checkpoint,
            tell,
        )
    report = {
        **setup,
        "planned_questions": len(questions.questions),
        # An answer that waits for its grade is not finished either.
        "stopped": progress.stopped or grader.stopped,
        **({"earlier": earlier.about()} if earlier is not None else {}),
        **summarize(progress.rows, configs),
    }
    return finish(report, args.output or REPORTS / f"{args.dataset}.json", show)


if __name__ == "__main__":
    sys.exit(guarded(main))
