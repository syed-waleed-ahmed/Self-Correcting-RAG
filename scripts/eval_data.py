"""Public datasets for the harder evaluations: download, verify, and take a seeded sample.

    python scripts/eval_data.py DIR                # all of them, about 53 MB
    python scripts/eval_data.py DIR --only squad

| Name | What it is | Licence |
| --- | --- | --- |
| ragtruth | RAGTruth: model answers in which people marked the unsupported parts | MIT |
| squad | SQuAD 2.0 dev: questions about Wikipedia paragraphs, half unanswerable | CC BY-SA 4.0 |
| multihop | MultiHop-RAG: questions that need 2 to 4 news articles, 12% unanswerable | ODC-BY |

DIR has to be outside the repository: only item ids and results are committed, never text
from a dataset. Every file is pinned by its SHA-256, which is checked on each use, and is
read as JSON and nothing else. Its text is untrusted input like any other document.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import urllib.request
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path
from typing import Any, TypeVar

Item = TypeVar("Item")

_RAGTRUTH = (
    "https://raw.githubusercontent.com/ParticleMedia/RAGTruth/"
    "c103204b9ce28d6bbad859304bf30de72b8ed8fe/dataset/"
)
# The GitHub repository links to this copy; its own dataset folder is gone.
_MULTIHOP = (
    "https://huggingface.co/datasets/yixuantt/MultiHopRAG/resolve/"
    "71ac0d0bd1f951d2d6b70311f7d2ae404e1ffa82/"
)


@dataclass(frozen=True)
class DataFile:
    url: str
    size: int
    sha256: str


@dataclass(frozen=True)
class Dataset:
    title: str
    licence: str
    homepage: str
    files: dict[str, DataFile]

    def about(self) -> dict[str, str]:
        """For the reports."""
        return {"title": self.title, "licence": self.licence, "homepage": self.homepage}


DATASETS = {
    "ragtruth": Dataset(
        "RAGTruth",
        "MIT",
        "https://github.com/ParticleMedia/RAGTruth",
        {
            "response.jsonl": DataFile(
                _RAGTRUTH + "response.jsonl",
                21_458_735,
                "e4c2e4ac24fff676d8984cc61c35d791612fadc58015335d97dd632375e18073",
            ),
            "source_info.jsonl": DataFile(
                _RAGTRUTH + "source_info.jsonl",
                15_117_971,
                "0dffc26ea9f3c1c3d7c7e8336b56ef1646e3cec876edffcca3c9c624d12d578b",
            ),
        },
    ),
    "squad": Dataset(
        "SQuAD 2.0 (dev)",
        "CC BY-SA 4.0",
        "https://rajpurkar.github.io/SQuAD-explorer/",
        {
            "dev-v2.0.json": DataFile(
                "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json",
                4_370_528,
                "80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8",
            )
        },
    ),
    "multihop": Dataset(
        "MultiHop-RAG",
        "ODC-BY 1.0",
        "https://github.com/yixuantt/MultiHop-RAG",
        {
            "MultiHopRAG.json": DataFile(
                _MULTIHOP + "MultiHopRAG.json",
                5_171_312,
                "03cfb4926461f868684903aadc8024447bdda5bb3f6804741424cce338515bff",
            ),
            "corpus.json": DataFile(
                _MULTIHOP + "corpus.json",
                6_785_567,
                "20b61b5ab84de84a927420c5d265b7ec8d859ae49980699958a787ade9e4d28f",
            ),
        },
    ),
}


# --- files ---------------------------------------------------------------------------------
def download(name: str, directory: Path) -> None:
    for filename, file in DATASETS[name].files.items():
        path = directory / name / filename
        if path.exists() and _sha256(path.read_bytes()) == file.sha256:
            print(f"{path}: already there")
            continue
        request = urllib.request.Request(file.url, headers={"user-agent": "dataset-download/1"})
        with urllib.request.urlopen(request, timeout=60) as response:
            content = response.read(file.size + 1)
        _check(content, file, filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        print(f"{path}: {len(content):,} bytes, checksum right")


def read(name: str, filename: str, directory: Path) -> Any:
    """The parsed file, if it is the pinned one."""
    path = directory / name / filename
    if not path.exists():
        sys.exit(f"{path} is missing. Run: python scripts/eval_data.py {directory} --only {name}")
    content = path.read_bytes()
    _check(content, DATASETS[name].files[filename], filename)
    if filename.endswith(".jsonl"):
        return [json.loads(line) for line in content.split(b"\n") if line.strip()]
    return json.loads(content)


def _check(content: bytes, file: DataFile, filename: str) -> None:
    if _sha256(content) != file.sha256:
        sys.exit(f"{filename} is not the expected file (its SHA-256 differs), so it is not used.")


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def interleave(*groups: Iterable[Item]) -> list[Item]:
    """The groups' items in turn, so that a run that stops early has some of each."""
    return [item for row in zip_longest(*groups) for item in row if item is not None]


# --- answers with human labels (for the judge) ---------------------------------------------
@dataclass(frozen=True)
class LabelledAnswer:
    id: str
    question: str
    passages: tuple[str, ...]
    answer: str
    labels: tuple[str, ...]  # the kinds of unsupported text that people marked in it

    @property
    def hallucinated(self) -> bool:
        return bool(self.labels)


def ragtruth(directory: Path, count: int, seed: int) -> list[LabelledAnswer]:
    """``count`` answers from the QA part of the test split, half of them with a marked
    hallucination, no two to the same question. Refusals that the annotators found wrong
    and cut-off answers are left out."""
    sources = {
        raw["source_id"]: raw["source_info"]
        for raw in read("ragtruth", "source_info.jsonl", directory)
        if raw["task_type"] == "QA"
    }
    answers = [
        raw
        for raw in read("ragtruth", "response.jsonl", directory)
        if raw["source_id"] in sources and raw["split"] == "test" and raw["quality"] == "good"
    ]
    random.Random(seed).shuffle(answers)
    used: set[str] = set()

    def pick(hallucinated: bool) -> list[LabelledAnswer]:
        picked: list[LabelledAnswer] = []
        for raw in answers:
            if len(picked) == count // 2:
                break
            if bool(raw["labels"]) != hallucinated or raw["source_id"] in used:
                continue
            used.add(raw["source_id"])
            source = sources[raw["source_id"]]
            picked.append(
                LabelledAnswer(
                    id=raw["id"],
                    question=source["question"],
                    passages=_passages(source["passages"]),
                    answer=raw["response"],
                    labels=tuple(sorted({label["label_type"] for label in raw["labels"]})),
                )
            )
        return picked

    # First the rarer kind: only 94 of the 150 questions have a hallucinated answer.
    return interleave(pick(True), pick(False))


def _passages(text: str) -> tuple[str, ...]:
    parts = re.split(r"(?:\A|\n)passage \d+:", text)
    return tuple(part.strip() for part in parts if part.strip())


# --- questions with their documents --------------------------------------------------------
@dataclass(frozen=True)
class Question:
    id: str
    question: str
    kind: str
    answers: tuple[str, ...] = ()  # any of them is right; none: the documents don't say
    evidence: tuple[tuple[str, str], ...] = ()  # (source, text) of what the answer rests on

    @property
    def answerable(self) -> bool:
        return bool(self.answers)


@dataclass(frozen=True)
class QuestionSet:
    documents: list[tuple[str, str]]  # (source, text)
    questions: list[Question]


def squad(directory: Path, count: int, seed: int) -> QuestionSet:
    """``count`` questions, half of them unanswerable, each about another paragraph.

    All 1,204 paragraphs of the dev set are the corpus, so the rest are distractors. The
    questions were written next to their paragraph and some are vague without it ("When
    did the war end?"). That makes retrieval harder, for every configuration alike.
    """
    documents, questions = [], []
    for article in read("squad", "dev-v2.0.json", directory)["data"]:
        for number, paragraph in enumerate(article["paragraphs"], start=1):
            source = f"{article['title']}-{number:03}.txt"
            documents.append((source, paragraph["context"]))
            for raw in paragraph["qas"]:
                answers = tuple(dict.fromkeys(answer["text"] for answer in raw["answers"]))
                questions.append(
                    Question(
                        id=raw["id"],
                        question=raw["question"].strip(),
                        kind="unanswerable" if raw["is_impossible"] else "answerable",
                        answers=() if raw["is_impossible"] else answers,
                        evidence=((source, "" if raw["is_impossible"] else answers[0]),),
                    )
                )
    random.Random(seed).shuffle(questions)
    used: set[str] = set()

    def pick(answerable: bool) -> list[Question]:
        picked: list[Question] = []
        for question in questions:
            source = question.evidence[0][0]
            if len(picked) == count // 2:
                break
            if question.answerable == answerable and source not in used:
                used.add(source)
                picked.append(question)
        return picked

    return QuestionSet(documents, interleave(pick(True), pick(False)))


def multihop(directory: Path, count: int, seed: int) -> QuestionSet:
    """``count`` questions over the 609 news articles: a quarter each that connect,
    compare or order facts from several articles, and a quarter that can't be answered.

    The questions name publishers and dates, so both are part of a document's name, which
    the models see with every passage.
    """
    names, documents = {}, []
    for raw in read("multihop", "corpus.json", directory):
        name = f"{raw['source']}, {raw['published_at'][:10]}: {raw['title']}"
        names[raw["url"]] = name
        documents.append((name, raw["body"]))
    kinds: dict[str, list[Question]] = {}
    for number, raw in enumerate(read("multihop", "MultiHopRAG.json", directory)):
        kind = raw["question_type"].removesuffix("_query")
        kinds.setdefault(kind, []).append(
            Question(
                id=f"mh{number}",  # they have no ids: the position in the file
                question=raw["query"].strip(),
                kind="unanswerable" if kind == "null" else kind,
                answers=() if kind == "null" else (raw["answer"],),
                evidence=tuple(
                    dict.fromkeys((names[e["url"]], e["fact"]) for e in raw["evidence_list"])
                ),
            )
        )
    rng = random.Random(seed)
    order = ("inference", "null", "comparison", "temporal")
    return QuestionSet(
        documents, interleave(*(rng.sample(kinds[kind], count // 4) for kind in order))
    )


QUESTION_SETS = {"squad": squad, "multihop": multihop}


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("directory", type=Path, help="where to put them, outside the repository")
    parser.add_argument("--only", choices=sorted(DATASETS), action="append")
    args = parser.parse_args()
    for name in args.only or DATASETS:
        download(name, args.directory)
    return 0


if __name__ == "__main__":
    sys.exit(main())
