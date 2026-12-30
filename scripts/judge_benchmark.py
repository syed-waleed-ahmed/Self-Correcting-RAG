"""Does the evaluator find unsupported statements? The old judge against the new one.

The answers come from RAGTruth (MIT licence, https://github.com/ParticleMedia/RAGTruth), in
which people marked every part of an answer that its passages don't support. Both judges
see the same answers and passages, and ask the same model:

* ``old``: the evaluator of version 0.7.7 (commit 244442a), which asked for a score from
  0 to 1. Its prompt, its parsing and its pass threshold are frozen below. An answer is
  flagged if the score is below that threshold.
* ``new``: the package's ``EvaluatorAgent``, which checks claim by claim. An answer is
  flagged if a claim is unsupported, which is when the pipeline corrects it.

A reply that can't be used counts as a wrong prediction. The intervals are for differences
between the judges on the same answers (paired bootstrap, ``paired_bootstrap.py``).

    python scripts/eval_data.py DATA --only ragtruth
    python scripts/judge_benchmark.py --data DATA --state STATE --model openai/gpt-oss-20b

It takes 200 requests for 100 answers, so more than a day on Groq's free tier: repeat the
command to continue. Run it where the ``.env`` file with the key is.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from eval_common import (
    REPORTS,
    RUNS,
    add_run_options,
    difference,
    finish,
    guarded,
    open_client,
    run_settings,
    share,
    text,
)
from eval_data import DATASETS, LabelledAnswer, ragtruth
from paired_bootstrap import interval_of

from scrag.agents import EvaluatorAgent, _parsing, _prompting, evaluator
from scrag.errors import LLMError
from scrag.evaluation_runs import Checkpoint, Row, code_fingerprint, slug, work_through
from scrag.llm.client import ChatClient
from scrag.models import Chunk, RetrievedChunk
from scrag.usage import UsageLedger, track_usage


# --- the old judge, as it was at commit 244442a: don't improve it --------------------------
class OldJudge:
    SYSTEM = (
        "You are an evaluator agent. Check whether a candidate answer is factually "
        "supported by the given context. Return JSON with two keys: 'score' (float "
        "between 0.0 and 1.0, higher means better grounded) and 'explanation' (a short "
        "string naming any unsupported or missing points). If the answer contradicts "
        "the context, give a low score (<0.4)."
    )
    _NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"
    _SCORE_RE = re.compile(
        rf"(?P<num>{_NUMBER})\s*(?:(?P<pct>%)|(?:/|\bout\s+of\b)\s*(?P<den>{_NUMBER}))?",
        re.IGNORECASE,
    )

    def __init__(self, client: ChatClient, model: str) -> None:
        self.client = client
        self.model = model

    def score(self, question: str, answer: str, passages: tuple[str, ...]) -> float | None:
        """None if the reply holds no score."""
        context = "\n\n".join(passages)
        try:
            content = self.client.complete(
                model=self.model,
                system=self.SYSTEM,
                user=(
                    f"User question:\n{question}\n\nContext:\n{context}\n\n"
                    f"Candidate answer:\n{answer}\n\nRespond with the JSON object only."
                ),
                temperature=0.0,
                json_mode=True,
            )
        except LLMError:
            return None
        obj = self._parse_object(content)
        return None if obj is None else self._parse_score(str(obj.get("score", "")))

    @staticmethod
    def _parse_object(content: str) -> dict[str, Any] | None:
        match = re.search(r"\{.*\}", content, re.DOTALL)
        for candidate in (content, match.group() if match else None):
            try:
                obj = json.loads(candidate or "")
            except ValueError:
                continue
            return obj if isinstance(obj, dict) else None
        return None

    @classmethod
    def _parse_score(cls, found: str) -> float | None:
        match = cls._SCORE_RE.search(found)
        if not match:
            return None
        value = float(match["num"])
        if match["pct"]:
            value /= 100.0
        elif match["den"] is not None:
            if float(match["den"]) <= 0:
                return None
            value /= float(match["den"])
        return max(0.0, min(1.0, value))


# --- asking --------------------------------------------------------------------------------
OLD_THRESHOLD = 0.7  # SCRAG_EVAL_THRESHOLD of that version


def ask_old(client: ChatClient, model: str, threshold: float, item: LabelledAnswer) -> Row:
    score = OldJudge(client, model).score(item.question, item.answer, item.passages)
    return {"flagged": None if score is None else score < threshold, "score": score}


def ask_new(judge: EvaluatorAgent, item: LabelledAnswer) -> Row:
    chunks = [
        RetrievedChunk(chunk=Chunk(id=str(n), source=f"passage {n}", text=passage), score=1.0)
        for n, passage in enumerate(item.passages, start=1)
    ]
    verdict = judge.evaluate(item.question, item.answer, chunks)
    unsupported = sum(not claim.supported for claim in verdict.claims)
    return {
        "flagged": unsupported > 0 if verdict.ok else None,
        "score": verdict.score,
        "claims": len(verdict.claims),
        "unsupported": unsupported,
        "abstained": verdict.abstained,
    }


def measure(item: LabelledAnswer, ask: Callable[[LabelledAnswer], Row]) -> Row:
    ledger = UsageLedger()
    with track_usage(ledger):
        verdict = ask(item)
    return {
        "labels": list(item.labels),
        **verdict,
        "requests": ledger.calls,
        "tokens": ledger.total_tokens,
        "output_tokens": ledger.completion_tokens,
    }


# --- counting ------------------------------------------------------------------------------
@dataclass(frozen=True)
class Pair:
    """Both judges' verdicts on one answer."""

    hallucinated: bool
    old: Row
    new: Row


Rule = Callable[[Pair], bool | None]  # whether an answer is flagged; None: unusable reply


def _metrics(rule: Rule, pairs: list[Pair]) -> dict[str, float | None]:
    tp = fp = fn = tn = 0
    for pair in pairs:
        flagged = rule(pair)
        if flagged is None:
            flagged = not pair.hallucinated  # unusable: wrong
        if pair.hallucinated:
            tp, fn = tp + flagged, fn + (not flagged)
        else:
            fp, tn = fp + flagged, tn + (not flagged)
    recall = tp / (tp + fn) if tp + fn else None
    specificity = tn / (tn + fp) if tn + fp else None
    return {
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": recall,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
        "balanced_accuracy": None
        if recall is None or specificity is None
        else (recall + specificity) / 2,
    }


def _metric(rule: Rule, name: str, pairs: list[Pair]) -> float | None:
    return _metrics(rule, pairs)[name]


METRICS = ("precision", "recall", "f1", "balanced_accuracy")


def below(name: str, threshold: float) -> Rule:
    def rule(pair: Pair) -> bool | None:
        row: Row = getattr(pair, name)
        if row["flagged"] is None:
            return None
        return row["score"] is not None and row["score"] < threshold  # None: it abstained

    return rule


def best_threshold(pairs: list[Pair]) -> float:
    """Of the old judge, by balanced accuracy on these same answers: no judge could know it.

    With few answers several thresholds are equally good. Of those the one with the best F1
    is taken, then the lowest: the row is the old judge at its best, and not the threshold
    that the rounding of two equal numbers prefers.
    """
    scores = {pair.old["score"] for pair in pairs if pair.old["score"] is not None}

    def worth(threshold: float) -> tuple[float, float, float]:
        found = _metrics(below("old", threshold), pairs)
        return (
            round(found["balanced_accuracy"] or 0, 9),
            round(found["f1"] or 0, 9),
            -threshold,
        )

    return max({*scores, 1.01}, key=worth)


def _judge(rule: Rule, pairs: list[Pair], strata: list[list[Pair]]) -> dict[str, Any]:
    values = _metrics(rule, pairs)
    entry: dict[str, Any] = {}
    for metric in METRICS:
        value = values[metric]
        found = interval_of(partial(_metric, rule, metric), strata)
        entry[metric] = None if value is None else round(value, 4)
        entry[f"{metric}_interval_95"] = found and [round(bound, 4) for bound in found]
    return entry


def _compare(
    rule: Rule, against: Rule, pairs: list[Pair], strata: list[list[Pair]]
) -> dict[str, Any]:
    def gain(metric: str, sample: list[Pair]) -> float | None:
        new, old = _metrics(rule, sample)[metric], _metrics(against, sample)[metric]
        return None if new is None or old is None else new - old

    entry = {}
    for metric in METRICS:
        value = gain(metric, pairs)
        found = interval_of(partial(gain, metric), strata)
        entry[metric] = {
            "difference": None if value is None else round(value, 4),
            "interval_95": found and [round(bound, 4) for bound in found],
        }
    return entry


def summarize(rows: list[Row], threshold: float) -> dict[str, Any]:
    by_item: dict[str, dict[str, Row]] = {}
    for row in rows:
        by_item.setdefault(row["id"], {})[row["judge"]] = row
    pairs = [
        Pair(bool(both["old"]["labels"]), both["old"], both["new"])
        for both in by_item.values()
        if len(both) == 2
    ]
    strata = [
        group for kind in (True, False) if (group := [p for p in pairs if p.hallucinated == kind])
    ]
    summary: dict[str, Any] = {
        "answers": len(pairs),
        "with_hallucination": sum(pair.hallucinated for pair in pairs),
    }
    if not pairs:
        return summary
    old, new = below("old", threshold), lambda pair: pair.new["flagged"]
    hindsight = best_threshold(pairs)
    summary["judges"] = {
        "old": _judge(old, pairs, strata),
        "new": _judge(new, pairs, strata),
        # For context, not a fair comparison: chosen on the answers it is measured on.
        "old_best_threshold_in_hindsight": {
            "threshold": hindsight,
            **_judge(below("old", hindsight), pairs, strata),
        },
        # What the user sees as "passed" or not; the pipeline corrects at any unsupported claim.
        "new_below_old_threshold": _judge(below("new", threshold), pairs, strata),
    }
    for name in ("old", "new"):
        verdicts: list[Row] = [getattr(pair, name) for pair in pairs]
        summary["judges"][name] |= {
            "unusable_replies": sum(row["flagged"] is None for row in verdicts),
            "requests": sum(row["requests"] for row in verdicts),
            "tokens_per_answer": round(sum(row["tokens"] for row in verdicts) / len(pairs)),
            "output_tokens_per_answer": round(
                sum(row["output_tokens"] for row in verdicts) / len(pairs)
            ),
        }

    def right(rule: Rule, pair: Pair) -> bool:
        return rule(pair) == pair.hallucinated

    summary["new_minus_old"] = _compare(new, old, pairs, strata)
    summary["new_minus_old_best_threshold"] = _compare(new, below("old", hindsight), pairs, strata)
    summary["only_new_right"] = sum(right(new, p) and not right(old, p) for p in pairs)
    summary["only_old_right"] = sum(right(old, p) and not right(new, p) for p in pairs)
    labels = sorted({label for pair in pairs for label in pair.old["labels"]})
    summary["found_by_label"] = {
        label: {
            "answers": len(marked := [p for p in pairs if label in p.old["labels"]]),
            "old": share(sum(old(p) is True for p in marked), len(marked)),
            "new": share(sum(new(p) is True for p in marked), len(marked)),
        }
        for label in labels
    }
    return summary


# --- output --------------------------------------------------------------------------------
def show(report: dict[str, Any]) -> None:
    print(
        f"{report['model']}: {report['answers']} of {report['planned_answers']} answers, "
        f"{report['with_hallucination']} with a marked hallucination"
    )
    if not report["answers"]:
        return
    print(
        f"{'judge':<32} {'prec.':>6} {'recall':>6} {'F1':>6} {'bal.acc':>7} {'unus.':>5} {'tok':>6}"
    )
    for name, row in report["judges"].items():
        print(
            f"{name:<32} {text(row['precision']):>6} {text(row['recall']):>6} "
            f"{text(row['f1']):>6} {text(row['balanced_accuracy']):>7} "
            f"{row.get('unusable_replies', ''):>5} {row.get('tokens_per_answer', ''):>6}"
        )
    for name in ("new_minus_old", "new_minus_old_best_threshold"):
        cells = ", ".join(f"{m} {difference(report[name][m])}" for m in METRICS)
        print(f"{name} (95% interval): {cells}")
    print(f"right alone: new {report['only_new_right']}, old {report['only_old_right']}")
    for label, row in report["found_by_label"].items():
        found = f"old {text(row['old'])}, new {text(row['new'])}"
        print(f"  {label:<24} {row['answers']:>3} answers: {found}")


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--data", type=Path, required=True, help="directory of eval_data.py")
    parser.add_argument("--model", default="openai/gpt-oss-20b", help="asked by both judges")
    parser.add_argument("--answers", type=int, default=100, help="half with a hallucination")
    add_run_options(parser)
    args = parser.parse_args()

    settings = run_settings(evaluator_model=args.model)
    items = ragtruth(args.data, args.answers, args.seed)
    client = open_client(args, settings, {args.model}, f"judge-{slug(args.model)}")
    new = EvaluatorAgent(client, args.model, max_tokens=settings.evaluator_max_tokens)
    setup = {
        "benchmark": "judge",
        "model": args.model,
        "seed": args.seed,
        "threshold": OLD_THRESHOLD,
        "evaluator_max_tokens": settings.evaluator_max_tokens,
        "reasoning_effort": settings.llm_reasoning_effort.get(args.model),
        "code": code_fingerprint(evaluator, _parsing, _prompting),
    }
    name = f"judge-{slug(args.model)}"
    judges: dict[str, Callable[[LabelledAnswer], Row]] = {
        "old": partial(ask_old, client, args.model, OLD_THRESHOLD),
        "new": partial(ask_new, new),
    }
    progress = work_through(
        (
            ({"id": item.id, "judge": judge}, partial(measure, item, ask))
            for item in items
            for judge, ask in judges.items()
        ),
        Checkpoint(args.checkpoint or RUNS / f"{name}.jsonl", setup, ("id", "judge")),
        lambda row: print(
            f"  {row['id']:>6} {row['judge']} marked={bool(row['labels'])!s:<5} "
            f"flagged={row['flagged']!s:<5} score={text(row['score'])} {row['tokens']} tokens",
            flush=True,
        ),
    )
    report = {
        **setup,
        "source": DATASETS["ragtruth"].about(),
        "planned_answers": len(items),
        "stopped": progress.stopped,
        **summarize(progress.rows, OLD_THRESHOLD),
    }
    return finish(report, args.output or REPORTS / f"{name}.json", show)


if __name__ == "__main__":
    sys.exit(guarded(main))
