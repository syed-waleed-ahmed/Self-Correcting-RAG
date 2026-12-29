"""Self-correction where retrieval is hard: SQuAD 2.0 and MultiHop-RAG.

The sample documents are too easy to tell configurations apart (docs/evaluation.md). These
questions have thousands of distracting passages, need several documents, or can't be
answered at all (``eval_data.py`` names the sources and licences). Four configurations
answer the same questions:

* ``hybrid``: hybrid retrieval and one generation, without any check.
* ``no_search``: the pipeline with SCRAG_MAX_CORRECTIVE_SEARCHES=0.
* ``self_correcting``: the whole pipeline.
* ``agent``: plan, tools, write, verify.

Right means that the answer contains the dataset's answer (yes or no: says it first), so no
model judges. An answer to an unanswerable question is wrong; declining it is right.
"Evidence" is the passage with the answer, or the sentences that the question rests on.

``0.7.7`` is a fifth one: the last release before the pipeline could search again and check
single claims, as it was, with its own chunks and models. It needs --earlier, the source of
that release (``earlier_release.py``).

    python scripts/eval_data.py DATA
    python scripts/hard_questions.py squad --data DATA --state STATE --retrieval-only
    python scripts/hard_questions.py squad --data DATA --state STATE --questions 40

With all four configurations a question takes about 6 requests to the generator's model and
4 to the evaluator's; ``0.7.7`` takes 3 to 5 more to the generator's. The same prompt is asked
only once, so configurations that do the same share the reply. Repeat the command to continue.
"""

from __future__ import annotations

import argparse
import re
import string
import sys
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from statistics import fmean
from typing import Any

import earlier_release
from earlier_release import EarlierRelease
from eval_common import (
    REPORTS,
    RUNS,
    add_run_options,
    difference,
    finish,
    guarded,
    open_client,
    open_container,
    provider_settings,
    run_settings,
    share,
    text,
)
from eval_data import DATASETS, QUESTION_SETS, Question
from paired_bootstrap import interval, interval_of

from scrag.agents.evaluator import declines
from scrag.container import Container, build_retriever
from scrag.errors import ScragError
from scrag.evaluation_compare import Answered, answer_setup, answer_with
from scrag.evaluation_runs import (
    Checkpoint,
    EvaluationStopped,
    Row,
    asking_through,
    work_through,
)
from scrag.models import RetrievedChunk
from scrag.reranker import without_reranking
from scrag.retriever import SupportsRetrieve
from scrag.usage import UsageLedger, track_usage

CONFIGS = ("hybrid", "no_search", "self_correcting", "agent")
EARLIER = earlier_release.RELEASE  # on request; its source is pinned, so the name says it all
COMPARED = (
    ("self_correcting", "hybrid"),
    ("self_correcting", "no_search"),
    ("agent", "self_correcting"),
    ("self_correcting", EARLIER),
)


# --- right or wrong ------------------------------------------------------------------------
_CITATION = re.compile(r"\[\d+\]")
_PUNCTUATION = str.maketrans(dict.fromkeys(string.punctuation + "\u2018\u2019\u201c\u201d", " "))
_LONG_ANSWER = 4  # words; from here on, most of them are enough


def _words(value: str) -> list[str]:
    words = _CITATION.sub(" ", value).lower().translate(_PUNCTUATION).split()
    return [word for word in words if word not in ("a", "an", "the")]


def is_right(answer: str, accepted: tuple[str, ...]) -> bool:
    said = _words(answer)
    for value in accepted:
        wanted = _words(value)
        if wanted in (["yes"], ["no"]):
            if next((word for word in said if word in ("yes", "no")), None) == wanted[0]:
                return True
        elif len(wanted) >= _LONG_ANSWER:
            if sum(word in said for word in wanted) >= 0.75 * len(wanted):
                return True
        elif wanted and f" {' '.join(wanted)} " in f" {' '.join(said)} ":
            return True
    return False


def evidence_recall(chunks: list[RetrievedChunk], question: Question) -> float | None:
    """The share of the question's evidence in ``chunks``; None if it has none."""
    if not question.answerable:
        return None
    found = [
        any(rc.chunk.source == source and _holds(rc.chunk.text, wanted) for rc in chunks)
        for source, wanted in question.evidence
    ]
    return sum(found) / len(found)


def _holds(passage: str, wanted: str) -> bool:
    passage, wanted = " ".join(passage.split()).lower(), " ".join(wanted.split()).lower()
    if wanted in passage:
        return True
    half = len(wanted) // 2  # a sentence can be divided between two chunks
    return half >= 40 and (wanted[:half] in passage or wanted[half:] in passage)


# --- answering -----------------------------------------------------------------------------
def measure(answer: Callable[[str], Answered], question: Question) -> Row:
    ledger = UsageLedger()
    try:
        with track_usage(ledger):
            answered = answer(question.question)
    except EvaluationStopped:
        raise
    except ScragError as exc:
        return {"error": exc.code}
    right = is_right(answered.answer, question.answers)
    return {
        "right": right,
        # An answer that gives a part and declines the rest was given, if the part is right.
        "refused": declines(answered.answer) and not right,
        "status": answered.status,
        "evidence_first": evidence_recall(answered.found_first, question),
        "evidence_found": evidence_recall(answered.found, question),
        "evidence_used": evidence_recall(answered.context, question),
        "searches": answered.searches,
        "attempts": answered.attempts,
        "requests": ledger.calls,
        "tokens": ledger.total_tokens,
    }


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
    summary["unanswerable"] = sum(row["kind"] == "unanswerable" for row in first)
    for config in configs:
        own = [found[config] for found in complete]
        summary["configs"][config] = {
            **_scores(own),
            **{
                name: _mean(own, name)
                for name in (
                    "evidence_first",
                    "evidence_found",
                    "evidence_used",
                    "searches",
                    "attempts",
                    "requests",
                    "tokens",
                )
            },
        }
    for config, other in COMPARED:
        if config not in configs or other not in configs:
            continue
        pairs = [(found[config], found[other]) for found in complete]
        strata = [
            group
            for kind in (True, False)
            if (group := [p for p in pairs if (p[0]["kind"] == "unanswerable") == kind])
        ]
        entry = {}
        for name in SCORES:
            value = _gain(name, pairs)
            found_interval = interval_of(partial(_gain, name), strata)
            entry[name] = {
                "difference": None if value is None else round(value, 4),
                "interval_95": found_interval and [round(b, 4) for b in found_interval],
            }
        summary["differences"][f"{config} - {other}"] = entry
    if "self_correcting" in configs:
        corrected = [
            row["evidence_found"] - row["evidence_first"]
            for found in complete
            if (row := found["self_correcting"])["evidence_first"] is not None
        ]
        if corrected:
            summary["evidence_by_corrective_search"] = {
                "questions": len(corrected),
                "difference": round(fmean(corrected), 4),
                "interval_95": [round(bound, 4) for bound in interval(corrected)],
            }
    return summary


def tell(row: Row) -> None:
    if "error" in row:
        found = f"ERROR {row['error']}"
    else:
        result = "right" if row["right"] else "refused" if row["refused"] else "wrong"
        found = (
            f"{result:<7} evidence {text(row['evidence_first'])} -> "
            f"{text(row['evidence_found'])}, {row['requests']} requests, {row['tokens']} tokens"
        )
    print(f"  {row['id']} {row['kind']:<12} {row['config']:<15} {found}", flush=True)


def show(report: dict[str, Any]) -> None:
    print(
        f"{report['dataset']['title']}: {report['questions']} of {report['planned_questions']} "
        f"questions, {report.get('unanswerable', 0)} unanswerable"
    )
    head = ("overall", "coverage", "of given", "refusals", "ev. 1st", "ev. all", "requests")
    print(f"{'config':<16} " + " ".join(f"{name:>8}" for name in head))
    names = (*SCORES, "evidence_first", "evidence_found", "requests")
    for config, row in report["configs"].items():
        print(f"{config:<16} " + " ".join(f"{text(row[name]):>8}" for name in names))
    for name, entry in report["differences"].items():
        print(f"{name}: " + ", ".join(f"{s} {difference(entry[s])}" for s in SCORES))
    if found := report.get("evidence_by_corrective_search"):
        print(f"evidence found by the corrective search: {difference(found)}")


# --- retrieval alone -----------------------------------------------------------------------
def retrieval_report(
    container: Container,
    questions: list[Question],
    top_k: int,
    earlier: EarlierRelease | None = None,
) -> dict[str, Any]:
    """Evidence recall of the first search. Without a model, so on as many as you like.
    With SCRAG_RERANK_MODEL set, hybrid retrieval is measured with and without it."""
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
        f"hybrid - dense {difference(report['hybrid_minus_dense'])}"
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
        earlier = EarlierRelease(
            earlier_release.load(args.earlier),
            args.state / f"index-{args.dataset}-{EARLIER}",
            settings,
        )
        models |= earlier.models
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

    assert container.pipeline is not None and container.agent is not None

    def answering(config: str) -> Callable[[str], Answered]:
        if config == EARLIER:
            assert earlier is not None
            return partial(earlier.answer, top_k=settings.top_k)
        return partial(answer_with, container, config, top_k=settings.top_k)

    setup = {"benchmark": args.dataset, **about, **answer_setup(container, settings.top_k)}
    checkpoint = Checkpoint(
        args.checkpoint or RUNS / f"{args.dataset}.jsonl", setup, ("id", "config")
    )
    with asking_through(client, container.pipeline, container.agent):
        progress = work_through(
            (
                (
                    {"id": question.id, "kind": question.kind, "config": config},
                    partial(measure, answering(config), question),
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
        "stopped": progress.stopped,
        **({"earlier": earlier.about()} if earlier is not None else {}),
        **summarize(progress.rows, configs),
    }
    return finish(report, args.output or REPORTS / f"{args.dataset}.json", show)


if __name__ == "__main__":
    sys.exit(guarded(main))
