"""Text chunking.

Splits documents into overlapping, roughly sentence-aligned character windows.
Whole-file "chunks" don't scale (retrieval precision collapses on long docs and
context windows overflow), so ingestion always chunks. The splitter prefers to
break on paragraph/sentence boundaries and falls back to hard character cuts.
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass

# Boundaries preferred for splitting, strongest first.
_PARAGRAPH = re.compile(r"\n\s*\n")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Chunker:
    """Character-window chunker with overlap.

    Args:
        chunk_size: Maximum chunk length in characters.
        overlap: Number of trailing characters carried into the next chunk.
    """

    chunk_size: int = 1000
    overlap: int = 150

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
        if len(text) <= self.chunk_size:
            return [text]

        chunks: list[str] = []
        current = ""
        for sent in self._sentences(text):
            if len(sent) > self.chunk_size:
                # A single over-long unit (e.g. a table or a boundary-less blob): flush
                # and split it. Those pieces already carry their own overlap.
                if current:
                    chunks.append(current)
                    current = ""
                chunks.extend(self._split_lines(sent))
                continue
            if not current:
                current = sent
            elif len(current) + 1 + len(sent) <= self.chunk_size:
                current = f"{current} {sent}"
            else:
                chunks.append(current)
                current = self._with_overlap(current, sent)
        if current:
            chunks.append(current)
        return [c.strip() for c in chunks if c.strip()]

    def _sentences(self, text: str) -> Iterator[str]:
        """Yield sentence-ish units split on paragraph then sentence boundaries."""
        for para in _PARAGRAPH.split(text):
            para = para.strip()
            if not para:
                continue
            for sent in _SENTENCE.split(para):
                sent = sent.strip()
                if sent:
                    yield sent

    def _split_lines(self, text: str) -> list[str]:
        """Split between lines, so that a table's rows stay whole; the overlap is whole
        lines too. Only a line that is itself too long is cut."""
        pieces: list[str] = []
        lines: deque[str] = deque()
        size = 0  # of ``lines``, each with its line break
        for line in text.split("\n"):
            if len(line) > self.chunk_size:
                if lines:
                    pieces.append("\n".join(lines))
                    lines.clear()
                    size = 0
                pieces.extend(self._hard_split(line))
                continue
            if lines and size + len(line) > self.chunk_size:
                pieces.append("\n".join(lines))
                while lines and (size - 1 > self.overlap or size + len(line) > self.chunk_size):
                    size -= len(lines.popleft()) + 1
            lines.append(line)
            size += len(line) + 1
        if lines:
            pieces.append("\n".join(lines))
        return pieces

    def _hard_split(self, text: str) -> list[str]:
        step = self.chunk_size - self.overlap  # > 0: overlap < chunk_size (enforced)
        return [text[i : i + self.chunk_size] for i in range(0, len(text), step)]

    def _with_overlap(self, previous: str, seg: str) -> str:
        """Seed the next chunk with overlap context, staying within chunk_size."""
        if self.overlap <= 0:
            return seg
        budget = self.chunk_size - len(seg) - 1
        if budget <= 0:
            return seg
        take = min(self.overlap, budget, len(previous))
        tail = previous[-take:].strip()
        return f"{tail} {seg}" if tail else seg
