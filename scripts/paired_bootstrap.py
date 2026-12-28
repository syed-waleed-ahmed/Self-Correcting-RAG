"""Paired bootstrap of hybrid minus dense retrieval, from `scrag eval --output` reports.

The averages in docs/evaluation.md say which mode scored higher; this says how
sure that is. Both modes answer the same 60 questions, so the comparison is
paired: resample the questions with replacement, take the mean per-question
difference each time, and report the 2.5th and 97.5th percentiles.

    python scripts/paired_bootstrap.py data/eval/reports/retrieval-k5.json

The other evaluation scripts take their intervals from here, too.
Standard library only, so it runs without the project installed.
"""

from __future__ import annotations

import json
import random
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from statistics import fmean
from typing import TypeVar

RESAMPLES = 10_000
METRICS = ("recall", "hit", "rr", "ndcg")

Item = TypeVar("Item")


def interval(deltas: list[float], seed: int = 0) -> tuple[float, float]:
    """95% interval of the mean difference."""
    found = interval_of(fmean, [deltas], seed)
    assert found is not None  # a mean always exists
    return found


def interval_of(
    statistic: Callable[[list[Item]], float | None], strata: Sequence[list[Item]], seed: int = 0
) -> tuple[float, float] | None:
    """95% interval of any statistic of the items, such as a difference in F1.

    Each stratum is resampled on its own, so a sample that was drawn with 50 items of two
    kinds keeps 50 of each. Resamples for which the statistic is undefined (None, such as
    the precision without a positive prediction) are left out.
    """
    rng = random.Random(seed)
    values = []
    for _ in range(RESAMPLES):
        sample = [item for items in strata for item in rng.choices(items, k=len(items))]
        value = statistic(sample)
        if value is not None:
            values.append(value)
    if not values:
        return None
    values.sort()
    return values[int(0.025 * len(values))], values[max(0, int(0.975 * len(values)) - 1)]


def compare(path: Path) -> None:
    report = json.loads(path.read_text(encoding="utf-8"))
    dense = {row["id"]: row for row in report["retrieval_dense"]["per_question"]}
    hybrid = {row["id"]: row for row in report["retrieval_hybrid"]["per_question"]}
    ids = sorted(dense)
    print(f"{path.name}: {len(ids)} questions, k = {report['retrieval_dense']['k']}")
    for metric in METRICS:
        deltas = [hybrid[i][metric] - dense[i][metric] for i in ids]
        low, high = interval(deltas)
        better = sum(d > 1e-12 for d in deltas)
        worse = sum(d < -1e-12 for d in deltas)
        print(
            f"  {metric:<6} dense {fmean(dense[i][metric] for i in ids):.3f}"
            f"  hybrid {fmean(hybrid[i][metric] for i in ids):.3f}"
            f"  difference {fmean(deltas):+.3f}  95% CI [{low:+.3f}, {high:+.3f}]"
            f"  better {better}, worse {worse}"
        )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python scripts/paired_bootstrap.py REPORT.json [REPORT.json ...]")
    for argument in sys.argv[1:]:
        compare(Path(argument))
