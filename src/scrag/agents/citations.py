"""The ``[1]`` marks with which an answer refers to its documents.

A model can cite a document that it was never given. Such a mark looks like evidence, so
it is removed; what stays in the text always leads to a document.
"""

from __future__ import annotations

import re

# Code is left alone: "values[1]" is not a citation. Neither is a Markdown link.
_CODE = re.compile(r"(```.*?(?:```|\Z)|`[^`\n]*`)", re.DOTALL)
_NUMBERS = r"[1-9]\d{0,2}(?:\s*[-\u2013]\s*[1-9]\d{0,2})?"  # "2" or "2-4"
_MARK = re.compile(
    r"(?P<space>[ \t]*)\[(?:documents?\s+)?"
    rf"(?P<numbers>{_NUMBERS}(?:\s*,\s*{_NUMBERS})*)\](?!\()",
    re.IGNORECASE,
)
# Some models count from 0. There is no document 0, but "values[0]" is not a citation.
_ZERO = re.compile(r"(?:[ \t]+|(?<=[.,;:!?)\]]))\[(?:documents?\s+)?0\](?!\()", re.IGNORECASE)
_GPT_OSS_MARK = re.compile(
    r"\u3010(\d{1,3})[^\u3011\n]*\u3011"
)  # as in "\u30101\u2020source\u3011"


def check_citations(answer: str, documents: int) -> tuple[str, list[int]]:
    """``answer`` with every citation as ``[n]``, and the documents it cites.

    ``[Document 2]``, ``[1, 2]`` and ``[1-3]`` are rewritten, citations of anything
    outside 1 to ``documents`` are removed. A range that goes beyond them is more likely
    something else ("[10-20] minutes") and stays.
    """
    cited: set[int] = set()

    def rewrite(match: re.Match[str]) -> str:
        numbers: dict[int, None] = {}
        for part in match["numbers"].split(","):
            first, *last = (int(number) for number in re.split(r"[-\u2013]", part))
            if last and not first < last[0] <= documents:
                return match[0]
            numbers |= dict.fromkeys(range(first, (last[0] if last else first) + 1))
        valid = [number for number in numbers if number <= documents]
        cited.update(valid)
        return match["space"] + "".join(f"[{number}]" for number in valid) if valid else ""

    parts = _CODE.split(answer)
    for i in range(0, len(parts), 2):
        text = _GPT_OSS_MARK.sub(lambda m: f"[{int(m[1])}]" if int(m[1]) else " [0]", parts[i])
        parts[i] = _MARK.sub(rewrite, _ZERO.sub("", text))
    return "".join(parts), sorted(cited)
