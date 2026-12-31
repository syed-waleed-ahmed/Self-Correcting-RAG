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
    DECIDING,
    REPORTS,
    RUNS,
    add_grading_option,
    add_run_options,
    difference,
    exact_interval,
    finish,
    guarded,
    open_client,
    open_container,
    open_graders,
    provider_settings,
    run_settings,
    share,
    sign_test,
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


# --- summary -------------------------------------------------------------------------------
def _unanswerable(row: Row) -> bool:
    return bool(row["kind"] == "unanswerable")


def _counts(rows: list[Row]) -> dict[str, tuple[int, int]]:
    """Each score as a count: how many, of how many."""
    answerable = [row for row in rows if not _unanswerable(row)]
    unanswerable = [row for row in rows if _unanswerable(row)]
    given = [row for row in rows if not row["refused"]]
    right = sum(row["right"] for row in rows)
    refused = sum(row["refused"] for row in unanswerable)
    return {
        "right_or_rightly_refused": (right + refused, len(rows)),
        "coverage": (sum(not row["refused"] for row in answerable), len(answerable)),
        "right_among_given": (right, len(given)),
        "right_refusals": (refused, len(unanswerable)),
    }


def _scores(rows: list[Row]) -> dict[str, float | None]:
    return {name: share(part, whole) for name, (part, whole) in _counts(rows).items()}


SCORES = ("right_or_rightly_refused", "coverage", "right_among_given", "right_refusals")


def _by_kind(rows: list[Row]) -> dict[str, dict[str, int]]:
    """What became of the questions of each kind. A sample has as many of each kind, which is
    not the dataset's mix, so a score over all questions describes the sample."""
    found: dict[str, dict[str, int]] = {}
    for row in rows:
        counts = found.setdefault(
            row["kind"], dict.fromkeys(("questions", "right", "refused", "wrong"), 0)
        )
        counts["questions"] += 1
        counts["right" if row["right"] else "refused" if row["refused"] else "wrong"] += 1
    return found


def _mean(rows: list[Row], name: str) -> float | None:
    values = [row[name] for row in rows if row.get(name) is not None]
    return round(fmean(values), 4) if values else None


def _gain(name: str, pairs: list[tuple[Row, Row]]) -> float | None:
    one, other = (_scores([pair[n] for pair in pairs])[name] for n in (0, 1))
    return None if one is None or other is None else one - other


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
        "sign_test_p": sign_test(len(better), len(worse)),
        "better_on": better,
        "worse_on": worse,
    }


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


def _found_more(rows: list[Row]) -> dict[str, Any]:
    """The evidence after all searches minus that of the first one, and minus what the first
    search finds among as many passages: the second number is what the new queries add."""
    return {
        **_paired([row["evidence_found"] - row["evidence_first"] for row in rows]),
        "passages": round(fmean(row["passages"] for row in rows), 2),
        "minus_same_budget": _paired(
            [row["evidence_found"] - row["evidence_same_budget"] for row in rows]
        ),
    }


def summarize(rows: list[Row], configs: list[str]) -> dict[str, Any]:
    """Only questions that every configuration answered, so all have the same ones."""
    by_question: dict[str, dict[str, Row]] = {}
    for row in rows:
        if "error" not in row:
            by_question.setdefault(row["id"], {})[row["config"]] = row
    complete = [found for found in by_question.values() if len(found) == len(configs)]
    summary: dict[str, Any] = {"questions": len(complete), "configs": {}, "differences": {}}
    # An answer that could not be made or graded takes its question out for every
    # configuration. These are the ones, so that no question goes missing unseen.
    summary["left_out"] = [
        [row["id"], row["config"], row["error"]] for row in rows if "error" in row
    ]
    if not complete:
        return summary
    first = [found[configs[0]] for found in complete]
    summary["unanswerable"] = sum(map(_unanswerable, first))
    for config in configs:
        own = [found[config] for found in complete]
        counts = _counts(own)
        summary["configs"][config] = {
            **_scores(own),
            # A share of a few dozen questions is a rough figure: its count, and the exact
            # interval of the share.
            "counts": {name: list(count) for name, count in counts.items()},
            "intervals_95": {
                name: exact_interval(part, whole) if whole else None
                for name, (part, whole) in counts.items()
            },
            "by_kind": _by_kind(own),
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
        # The sample has a set number of questions of each kind, so a resample keeps them.
        strata = [
            [pair for pair in pairs if pair[0]["kind"] == kind]
            for kind in dict.fromkeys(pair[0]["kind"] for pair in pairs)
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
            again = [row for row in searched if row["searches"] > 1]
            summary["evidence_by_corrective_search"] = {
                "questions": len(searched),
                **_found_more(searched),
                # A question without a second search adds nothing to the means above.
                "searched_again": len(again),
                **({"of_those": _found_more(again)} if again else {}),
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


def _counted(name: str, row: dict[str, Any]) -> str:
    """ "coverage 22 of 30 [0.54, 0.88]" """
    part, whole = row["counts"][name]
    if not whole:
        return f"{name} of none"
    low, high = row["intervals_95"][name]
    return f"{name} {part} of {whole} [{low:.2f}, {high:.2f}]"


def show(report: dict[str, Any]) -> None:
    print(
        f"{report['dataset']['title']}: {report['questions']} of {report['planned_questions']} "
        f"questions, {report.get('unanswerable', 0)} unanswerable"
    )
    if left_out := report.get("left_out"):
        reasons = Counter(error for _, _, error in left_out)
        print("left out: " + "; ".join(f"{count} x {error}" for error, count in reasons.items()))
    if not report["configs"]:
        return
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
    for config, row in report["configs"].items():
        print(f"{config}: " + ", ".join(_counted(name, row) for name in SCORES))
        kinds = "; ".join(
            f"{kind} {found['right']} right, {found['refused']} refused, {found['wrong']} wrong"
            for kind, found in row["by_kind"].items()
        )
        print(f"{config} by kind: {kinds}")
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
        if those := found.get("of_those"):
            print(
                f"it searched again on {found['searched_again']} of {found['questions']} "
                f"questions; on those: {difference(those)}; against as many passages "
                f"({those['passages']}): {difference(those['minus_same_budget'])}"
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
    add_grading_option(parser)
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
        "settings": {name: getattr(settings, name) for name in DECIDING},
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
