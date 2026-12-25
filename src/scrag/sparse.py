"""In-process BM25 keyword index.

Dense embeddings blur exact identifiers (error codes, config names, version
numbers); BM25 matches them reliably. The index is small and dependency-free and
is rebuilt from the vector store's chunks whenever the store's revision changes.

Tokenization keeps compound identifiers whole *and* indexes their parts, so
``demo_budget_exhausted`` matches both the exact code and the word "budget".
Words are recognised in every script. Text that is written without spaces, such
as Chinese, Japanese or Thai, is indexed in pairs of neighbouring characters.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Hashable, Iterable, Sequence
from itertools import pairwise
from typing import TypeVar

K = TypeVar("K", bound=Hashable)

# How the Unicode names of letters start in scripts without spaces between words. Korean has
# spaces, but joins particles to its words, so whole words would rarely match there either.
_UNSPACED_RE = re.compile(
    "CJK |IDEOGRAPHIC |BOPOMOFO |HIRAGANA |KATAKANA|HALFWIDTH |HANGUL |THAI |LAO |KHMER |MYANMAR "
)


class _Kinds(dict[int, str]):
    """The kind of every character, for ``str.translate``.

    ``l`` Latin letter or digit, ``o`` letter or digit of another script, ``u`` letter of a
    script without spaces, ``m`` mark or joiner inside a word, ``-`` one of ``._-``, and a
    space for all that only separates words.

    A looked-up kind is kept, up to ``MAX_KEPT``: enough for every script in daily use, while
    a visitor who sends all of Unicode would otherwise fill 78 MB of a 512 MB instance.
    """

    MAX_KEPT = 10_000

    def __missing__(self, code: int) -> str:
        char = chr(code)
        category = unicodedata.category(char)
        name = unicodedata.name(char, "")
        if char in "._-":
            kind = "-"
        elif category in ("Mn", "Mc") or char in "\u200c\u200d":
            kind = "m"
        elif category[0] != "L" and category not in ("Nd", "Nl"):
            kind = " "
        elif char.isascii() or name.startswith("LATIN "):
            kind = "l"
        elif _UNSPACED_RE.match(name) and category != "Nd":
            kind = "u"
        else:
            kind = "o"
        if len(self) < self.MAX_KEPT:
            self[code] = kind
        return kind


_KINDS = _Kinds()
# Over kinds, not characters. A word ends where Latin letters meet another script, because
# "使用Docker部署" has to match "docker". Words joined by '.', '_' or '-' form one compound
# token (e.g. "x-request-id").
_WORD_RE = re.compile(r"(?:l[lm]*|o[om]*)(?:-(?:l[lm]*|o[om]*))*|u[um]*")
_LETTER_RE = re.compile(r"um*")  # with its vowel signs and tone marks
_PART_RE = re.compile(r"[._-]")
# Zero-width joiners and variation selectors: the same word is written with and without them.
_INVISIBLE_RE = re.compile("[\u200c\u200d\ufe00-\ufe0f\U000e0100-\U000e01ef]")

STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "but",
        "by",
        "can",
        "do",
        "does",
        "did",
        "for",
        "from",
        "has",
        "have",
        "how",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "so",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "about",
        "after",
        "before",
        "between",
        "both",
        "each",
        "more",
        "most",
        "other",
        "some",
        "such",
        "only",
        "own",
        "same",
        "too",
        "very",
        "just",
        "should",
        "could",
        "may",
        "might",
        "must",
        "also",
        "any",
        "all",
        "not",
        "no",
        "nor",
        "via",
        "per",
        "used",
        "use",
        "using",
    ]
)


def split_words(text: str) -> list[str]:
    """Lowercase words without stopwords; compounds are kept whole plus split.

    Text without spaces between words stays in one piece up to the next separator.
    """
    words: list[str] = []
    text = text.lower()
    for match in _WORD_RE.finditer(text.translate(_KINDS)):
        word = text[match.start() : match.end()]
        parts = _PART_RE.split(word)
        if len(parts) > 1:
            words.append(word)
        words.extend(p for p in parts if p not in STOPWORDS)
    return words


def tokenize(text: str, *, single_letters: bool = False) -> list[str]:
    """The words of ``text``, with character pairs for text that has no spaces.

    ``single_letters`` adds the characters of those pairs. Documents are indexed with them, so
    that a question about a word of one character finds it; in a question they would match
    every text that shares a character.
    """
    tokens: list[str] = []
    # NFC: a letter and its accent can be one character or two.
    for word in split_words(unicodedata.normalize("NFC", _INVISIBLE_RE.sub("", text))):
        if _KINDS[ord(word[0])] != "u":
            tokens.append(word)
            continue
        letters = [
            word[match.start() : match.end()]
            for match in _LETTER_RE.finditer(word.translate(_KINDS))
        ]
        pairs = [first + second for first, second in pairwise(letters)]
        tokens += pairs or letters
        if pairs and single_letters:
            tokens += letters
    return tokens


class BM25Index:
    """Okapi BM25 over a fixed list of texts (row-aligned with a vector store)."""

    def __init__(self, texts: Sequence[str], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.size = len(texts)
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self._doc_len: list[int] = []
        for idx, text in enumerate(texts):
            counts = Counter(tokenize(text, single_letters=True))
            self._doc_len.append(sum(counts.values()))
            for term, tf in counts.items():
                self._postings[term].append((idx, tf))
        self._avgdl = (sum(self._doc_len) / self.size) if self.size else 0.0
        self._idf = {
            term: math.log(1.0 + (self.size - len(p) + 0.5) / (len(p) + 0.5))
            for term, p in self._postings.items()
        }

    def scores(self, query: str) -> dict[int, float]:
        """BM25 score for every row containing at least one query term."""
        result: dict[int, float] = defaultdict(float)
        if not self.size:
            return result
        for term in set(tokenize(query)):
            idf = self._idf.get(term)
            if idf is None:
                continue
            for idx, tf in self._postings[term]:
                norm = 1.0 - self.b + self.b * self._doc_len[idx] / (self._avgdl or 1.0)
                result[idx] += idf * tf * (self.k1 + 1.0) / (tf + self.k1 * norm)
        return result

    def top(self, query: str, n: int) -> list[tuple[int, float]]:
        """The ``n`` best ``(row, score)`` pairs with a positive score, best first."""
        ranked = sorted(self.scores(query).items(), key=lambda kv: (-kv[1], kv[0]))
        return ranked[:n]


def reciprocal_rank_fusion(rankings: Iterable[Sequence[K]], k: int = 60) -> dict[K, float]:
    """Fuse ranked lists of ids: each list adds ``1 / (k + rank)`` (rank from 1)."""
    fused: dict[K, float] = defaultdict(float)
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            fused[idx] += 1.0 / (k + rank)
    return fused
