from __future__ import annotations

import re
import time

import pytest

from scrag.chunking import Chunker


def test_empty_text_yields_no_chunks():
    assert Chunker().split("   ") == []


def test_short_text_is_single_chunk():
    text = "One short sentence."
    assert Chunker(chunk_size=1000, overlap=100).split(text) == [text]


def test_long_text_is_split_and_bounded():
    chunker = Chunker(chunk_size=80, overlap=20)
    text = " ".join(f"Sentence number {i} about retrieval." for i in range(40))
    chunks = chunker.split(text)
    assert len(chunks) > 1
    # Overlap can extend a chunk slightly past chunk_size, but not unboundedly.
    for c in chunks:
        assert len(c) <= chunker.chunk_size + chunker.overlap + 1


def test_hard_split_of_a_single_long_token():
    chunker = Chunker(chunk_size=50, overlap=10)
    text = "x" * 500  # no natural boundaries
    chunks = chunker.split(text)
    assert len(chunks) > 1
    assert all(len(c) <= chunker.chunk_size for c in chunks)


def test_reconstruction_covers_all_content():
    chunker = Chunker(chunk_size=60, overlap=15)
    text = " ".join(f"word{i}" for i in range(100))
    joined = " ".join(chunker.split(text))
    # Every original token survives chunking (overlap may duplicate some).
    for token in ("word0", "word50", "word99"):
        assert token in joined


def test_invalid_overlap_rejected():
    with pytest.raises(ValueError):
        Chunker(chunk_size=100, overlap=100)


def test_the_rows_of_a_table_are_not_cut_in_the_middle():
    rows = [
        f"Order: A-{r:03}; " + "; ".join(f"Attribute {c}: value {r}.{c}" for c in range(13))
        for r in range(60)
    ]

    chunks = Chunker(chunk_size=1000, overlap=150).split("\n".join(rows))

    assert all(len(chunk) <= 1000 for chunk in chunks)
    assert {line for chunk in chunks for line in chunk.split("\n")} == set(rows)


def test_short_rows_still_overlap_between_chunks():
    rows = [f"Order: A-{r:03}; Price: {r}" for r in range(200)]

    chunks = Chunker(chunk_size=1000, overlap=150).split("\n".join(rows))

    for before, after in zip(chunks, chunks[1:], strict=False):
        shared = [line for line in after.split("\n") if line in before.split("\n")]
        assert shared
        assert len("\n".join(shared)) <= 150


def test_a_row_longer_than_a_chunk_is_cut_and_its_neighbours_are_not():
    chunks = Chunker(chunk_size=1000, overlap=150).split(f"first row\n{'x' * 2500}\nlast row")

    assert chunks[0].startswith("first row\nx")
    assert chunks[-1].endswith("x\nlast row")
    assert all(len(chunk) <= 1000 for chunk in chunks)


PROSE = "\n\n".join(
    f"## Section {i}\n\nThe fee of case {i} is {i} EUR. It is paid by the tenant,\nor by the "
    f"landlord. Case {i} ends here."
    for i in range(40)
)


@pytest.mark.parametrize("size", [200, 1000])
def test_chunks_are_contiguous_pieces_that_start_and_end_between_words(size):
    chunks = Chunker(chunk_size=size, overlap=size // 7).split(PROSE)
    covered = 0
    for chunk in chunks:
        start = PROSE.index(chunk)  # exactly as it is in the document, line breaks included
        assert start == 0 or PROSE[start - 1].isspace()
        assert not PROSE[covered:start].strip()  # nothing is left out
        assert start + len(chunk) > covered
        covered = start + len(chunk)
        assert covered == len(PROSE) or PROSE[covered].isspace()
    assert covered == len(PROSE)


def test_a_heading_stays_with_its_text():
    for chunk in Chunker(chunk_size=200, overlap=30).split(PROSE):
        assert not chunk.split("\n")[-1].startswith("#")


def test_an_outline_of_headings_is_not_cut_into_single_lines():
    outline = "\n\n".join(f"# option {i}: what it does and when to use it" for i in range(299))
    chunks = Chunker(chunk_size=1000, overlap=150).split(outline)
    assert len(chunks) < 2 * len(outline) / 1000
    assert all(chunk.startswith("# option") for chunk in chunks)
    start = time.perf_counter()
    assert len(Chunker(chunk_size=1000, overlap=150).split("# a\n\n" * 50_000)) < 600
    assert time.perf_counter() - start < 5


def test_the_overlap_repeats_whole_sentences_or_words():
    short = Chunker(chunk_size=100, overlap=40).split(
        " ".join(f"This is no. {i}." for i in range(30))
    )
    assert all(chunk.startswith("This is no") or chunk[0].isdigit() for chunk in short)
    long = "word " * 30 + "end. "
    first, second = Chunker(chunk_size=200, overlap=40).split(long + long)
    assert second.startswith("word") and len(second) > len(long)


def test_the_last_chunk_is_not_a_mere_repetition():
    # 1,800 characters used to give 1,000, 950 and the last 100 of these again.
    assert [len(c) for c in Chunker(chunk_size=1000, overlap=150).split("x" * 1800)] == [1000, 950]


@pytest.mark.parametrize("mark", ["\u06d4 ", "\u061f ", "\u0964 ", "\u3002"])
def test_sentences_of_other_scripts_stay_whole(mark):
    sentence = "\u0627\u0628" * 12 + mark
    chunks = Chunker(chunk_size=100, overlap=0).split(sentence * 20)
    assert all(chunk.endswith(mark.strip()) for chunk in chunks)


class WordCounter:
    """Counts words as tokens."""

    def __init__(self, limit: int | None) -> None:
        self.limit = limit

    def token_limit(self) -> int | None:
        return self.limit

    def token_starts(self, text: str) -> list[int]:
        return [match.start() for match in re.finditer(r"\S+", text)]


def test_no_chunk_has_more_tokens_than_the_model_reads():
    chunks = Chunker(chunk_size=1000, overlap=150, tokens=WordCounter(50)).split(PROSE)
    assert all(len(chunk.split()) <= 50 for chunk in chunks)
    assert max(len(chunk) for chunk in chunks) < 1000
    assert "Case 39 ends here." in chunks[-1]
    # Without a known limit, only the characters count.
    unlimited = Chunker(chunk_size=1000, overlap=150, tokens=WordCounter(None)).split(PROSE)
    assert unlimited == Chunker(chunk_size=1000, overlap=150).split(PROSE)


@pytest.mark.parametrize(
    "text", ["a" + " " * 500_000 + "b", "\n" * 500_000 + "b", ". " * 200_000, "a\n \n" * 100_000]
)
def test_unusual_texts_take_no_unusual_time(text):
    start = time.perf_counter()
    assert Chunker().split(text)
    assert time.perf_counter() - start < 5
