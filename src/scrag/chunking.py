"""Text chunking.

Splits documents into overlapping passages. Whole-file "chunks" don't scale (retrieval
precision collapses on long docs and context windows overflow), so ingestion always
chunks.

A chunk is a contiguous piece of the document, line breaks and headings included, so
that it can be shown and found again in its source. It ends after a sentence where
possible, otherwise after a line (a table's rows stay whole), a word or, in text
without any of these, anywhere.

Two limits apply. ``chunk_size`` is in characters. The other one is the embedding
model's: it reads a fixed number of tokens and ignores the rest without a warning.
1,000 characters of English are about 220 tokens, but as many characters of German,
Urdu or a table can be two or three times that, and the part beyond the model's limit
could never be found.
"""

from __future__ import annotations

import re
from bisect import bisect_left
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

# Where a text may be divided, best first. Urdu, Arabic, Hindi, Chinese and Japanese end
# their sentences with other characters, the last two without a space behind them.
_BREAKS = (
    re.compile(r"\n\s*\n|(?<=[.!?\u06d4\u061f\u0964])\s+|(?<=[\u3002\uff01\uff1f])\s*"),
    re.compile(r"\n\s*"),
    re.compile(r"\s+"),
)
_SENTENCE = 0  # index in _BREAKS
_HEADING = re.compile(r"#{1,6}[ \t][^\n]*\Z")  # Markdown, on a line of its own
_LINE_START = re.compile(r"(?<=\n)\S")
_WORD_START = re.compile(r"(?<=\s)\S")

Fits = Callable[[int, int], bool]  # whether text[start:end] is within the limits


@runtime_checkable
class TokenCounter(Protocol):
    """An embedder that knows how much of a text its model reads."""

    def token_limit(self) -> int | None:
        """How many tokens of a text the model reads (None: unknown)."""

    def token_starts(self, text: str) -> Sequence[int]:
        """The position in ``text`` where each of its tokens starts, in order."""


@dataclass(frozen=True)
class _Unit:
    """A piece of the text that stays whole."""

    start: int
    end: int
    level: int  # index in _BREAKS of what separates it; len(_BREAKS): nothing does


@dataclass(frozen=True)
class Chunker:
    """Chunker with overlap.

    Args:
        chunk_size: Maximum chunk length in characters.
        overlap: How many characters of a chunk the next one may repeat.
        tokens: The embedder, if it can count tokens; its limit then applies as well.
    """

    chunk_size: int = 1000
    overlap: int = 150
    tokens: TokenCounter | None = None

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if self.overlap < 0:
            raise ValueError("overlap must be non-negative")
        if self.overlap >= self.chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")

    def split(self, text: str) -> list[str]:
        """Split ``text`` into non-empty chunks, none longer than ``chunk_size``."""
        text = text.strip()
        if not text:
            return []
        fits = self._limits(text)
        if fits(0, len(text)):
            return [text]
        chunks = (text[start:end].strip() for start, end in self._spans(text, fits))
        return [chunk for chunk in chunks if chunk]

    def _limits(self, text: str) -> Fits:
        limit = None if self.tokens is None else self.tokens.token_limit()
        if self.tokens is None or limit is None:
            return lambda start, end: end - start <= self.chunk_size
        tokens = self.tokens.token_starts(text)

        def fits(start: int, end: int) -> bool:
            if end - start > self.chunk_size:
                return False
            return bisect_left(tokens, end) - bisect_left(tokens, start) <= limit

        return fits

    def _spans(self, text: str, fits: Fits) -> Iterator[tuple[int, int]]:
        """Where each chunk starts and ends: it takes as many units as it can hold."""
        start = 0
        units: list[_Unit] = []  # the chunk so far, without those it only repeats
        for unit in self._units(text, 0, len(text), _SENTENCE, fits):
            if units and not fits(start, unit.end):
                # A heading goes with what follows it, if anything else is left here.
                last = len(units)
                while last and _HEADING.match(text, units[last - 1].start, units[last - 1].end):
                    last -= 1
                last = last or len(units)
                yield start, units[last - 1].end
                units, repeated = units[last:], units[:last]
                if units and not fits(units[0].start, unit.end):
                    yield units[0].start, units[-1].end
                    units = []
                    start = unit.start
                elif units:
                    start = units[0].start
                else:
                    start = self._overlap_start(text, repeated, unit, fits)
            units.append(unit)
        yield start, units[-1].end

    def _units(self, text: str, start: int, end: int, level: int, fits: Fits) -> Iterator[_Unit]:
        """The sentences of ``text[start:end]``; those that are too long for a chunk in
        lines, too long lines in words, and too long words in equal parts."""
        if level == len(_BREAKS):
            step = max(1, self.chunk_size // 20)
            while step > 1 and not fits(start, start + step):
                step //= 2
            for at in range(start, end, step):
                yield _Unit(at, min(at + step, end), level)
            return
        at = start
        for match in _BREAKS[level].finditer(text, start, end):
            if at < match.start():
                yield from self._whole_or_divided(text, at, match.start(), level, fits)
            at = match.end()
        if at < end:
            yield from self._whole_or_divided(text, at, end, level, fits)

    def _whole_or_divided(
        self, text: str, start: int, end: int, level: int, fits: Fits
    ) -> Iterator[_Unit]:
        if fits(start, end):
            yield _Unit(start, end, level)
        else:
            yield from self._units(text, start, end, level + 1, fits)

    def _overlap_start(self, text: str, before: list[_Unit], unit: _Unit, fits: Fits) -> int:
        """Where the chunk with ``unit`` starts, to repeat the end of the one before."""
        last = before[-1]
        earliest = last.end - self.overlap
        starts = [u.start for u in before if u.start >= earliest]
        if not starts and last.level == _SENTENCE:
            # Repeat a part of the long sentence; of a list or a small table, whole lines.
            for pattern in (_LINE_START, _WORD_START):
                starts = starts or [m.start() for m in pattern.finditer(text, earliest, last.end)]
        return next((start for start in starts if fits(start, unit.end)), unit.start)
