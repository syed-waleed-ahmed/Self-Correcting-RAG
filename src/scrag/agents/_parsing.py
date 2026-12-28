"""Read numbers and JSON from LLM output that may not follow the requested format.

A score that is unclear stays unknown. Guessing would turn a broken reply into a verdict:
"3", meant on a scale of ten, must not count as full marks.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any

from ..loaders import storable_json

_NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
# A number, optionally followed by a percent sign or a "/ N" / "out of N" scale.
_SCORE_RE = re.compile(
    rf"(?<![\w.])(?P<num>{_NUMBER})\s*(?:(?P<pct>%)|(?:/|\bout\s+of\b)\s*(?P<den>{_NUMBER}))?",
    re.IGNORECASE,
)
_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)


def normalize_score(value: object) -> float | None:
    """The score in ``value`` on a scale of 0 to 1, or None if there is no clear one.

    ``value`` is a number, or text with decimals (``0.8``), percentages (``85%``) or a
    stated scale (``8/10``, ``9 out of 10``). Numbers outside 0 to 1 are not scores on
    this scale, so they are ignored; two different scores in one text are unclear.
    """
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int | float):
        return _in_range(float(value))
    found = {
        score for match in _SCORE_RE.finditer(str(value)) if (score := _read(match)) is not None
    }
    return found.pop() if len(found) == 1 else None


def _read(match: re.Match[str]) -> float | None:
    number = float(match["num"])
    if match["pct"]:
        number /= 100.0
    elif match["den"] is not None:
        denominator = float(match["den"])
        if denominator <= 0:
            return None
        number /= denominator
    return _in_range(number)


def _in_range(number: float) -> float | None:
    return number if math.isfinite(number) and 0.0 <= number <= 1.0 else None


def parse_json_object(text: str | None) -> dict[str, Any] | None:
    """Parse a JSON object from ``text``, tolerating surrounding prose/fences."""
    if not text:
        return None
    match = _JSON_OBJECT_RE.search(text)
    for candidate in (text, match.group() if match else None):
        if candidate is None:
            continue
        try:
            # Escapes such as "\\ud83d" can hide what no response can be encoded with.
            obj = storable_json(json.loads(candidate))
        except (ValueError, RecursionError):  # ValueError: also a number with too many digits
            continue
        if isinstance(obj, dict):
            return obj
    return None
