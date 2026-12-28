"""The ``[1]`` marks with which an answer refers to its documents.

A model can cite a document that it was never given. Such a mark looks like evidence, so
it is removed; what stays in the text always leads to a document.
"""

from __future__ import annotations

import re

# Code is left alone: "values[1]" is not a citation. Neither is a Markdown link.
_CODE = re.compile(r"(```.*?(?:```|\Z)|`[^`\n]*`)", re.DOTALL)
_MARK = re.compile(
    r"(?P<space>[ \t]*)\[(?:documents?\s+)?"
    r"(?P<numbers>[1-9]\d{0,2}(?:\s*,\s*[1-9]\d{0,2})*)\](?!\()",
    re.IGNORECASE,
)
_GPT_OSS_MARK = re.compile(
    r"\u3010(\d{1,3})[^\u3011\n]*\u3011"
)  # as in "\u30101\u2020source\u3011"


def check_citations(answer: str, documents: int) -> tuple[str, list[int]]:
    """``answer`` with every citation as ``[n]``, and the documents it cites.

    ``[Document 2]`` and ``[1, 2]`` are rewritten, citations of anything outside
    1 to ``documents`` are removed.
    """
    cited: set[int] = set()

    def rewrite(match: re.Match[str]) -> str:
        numbers = dict.fromkeys(int(number) for number in match["numbers"].split(","))
        valid = [number for number in numbers if number <= documents]
        cited.update(valid)
        return match["space"] + "".join(f"[{number}]" for number in valid) if valid else ""

    parts = _CODE.split(answer)
    parts[::2] = [_MARK.sub(rewrite, _GPT_OSS_MARK.sub(r"[\1]", part)) for part in parts[::2]]
    return "".join(parts), sorted(cited)
