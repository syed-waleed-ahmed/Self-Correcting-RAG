"""The evaluation scripts: samples, faults and how results are counted (no network)."""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
import tarfile
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest

from scrag.config import Settings
from scrag.evaluation_compare import answer_with
from scrag.evaluation_runs import NO_LIMITS, EvaluationStopped, PacedClient, asking_through
from scrag.llm.client import OpenAICompatibleClient
from scrag.models import Chunk, RetrievedChunk

from .conftest import ABSTAINS, FakeChatClient, make_container, ratings, verdict

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import earlier_release  # noqa: E402
import eval_common  # noqa: E402
import eval_data  # noqa: E402
import fault_injection as faults  # noqa: E402
import hard_questions as hard  # noqa: E402
import judge_benchmark as judge  # noqa: E402
from paired_bootstrap import interval, interval_of  # noqa: E402


# --- intervals -----------------------------------------------------------------------------
def test_intervals_of_a_mean_and_of_a_ratio():
    low, high = interval([1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
    assert low < 0.5 < high
    assert interval_of(lambda sample: None, [[1, 2]]) is None
    # Each stratum keeps its size, so its share of the sample is always the same.
    share = interval_of(lambda s: sum(s) / len(s), [[1] * 3, [0] * 9])
    assert share == (0.25, 0.25)


# --- datasets ------------------------------------------------------------------------------
def write(tmp_path, monkeypatch, name, filename, content: str) -> None:
    """A small dataset file, pinned like a real one."""
    (tmp_path / name).mkdir(exist_ok=True)
    (tmp_path / name / filename).write_bytes(content.encode())
    monkeypatch.setitem(
        eval_data.DATASETS[name].files,
        filename,
        eval_data.DataFile("", len(content), hashlib.sha256(content.encode()).hexdigest()),
    )


def test_another_file_than_the_pinned_one_is_not_read(tmp_path):
    (tmp_path / "squad").mkdir()
    (tmp_path / "squad" / "dev-v2.0.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="SHA-256"):
        eval_data.squad(tmp_path, 2, 0)
    with pytest.raises(SystemExit, match="missing"):
        eval_data.multihop(tmp_path, 4, 0)


def test_every_download_is_pinned_and_encrypted():
    for dataset in eval_data.DATASETS.values():
        assert dataset.licence and dataset.homepage.startswith("https://")
        for file in dataset.files.values():
            assert file.url.startswith("https://") and len(file.sha256) == 64


def test_labelled_answers_are_balanced_and_about_different_questions(tmp_path, monkeypatch):
    def lines(rows):
        return "".join(json.dumps(row) + "\n" for row in rows)

    sources = [
        {
            "source_id": str(n),
            "task_type": "QA" if n < 8 else "Summary",
            "source_info": {"question": f"q{n}", "passages": "passage 1:One.\n\npassage 2:Two.\n"},
        }
        for n in range(10)
    ]
    label = {"label_type": "Evident Conflict", "text": "x"}
    answers = [
        {
            "id": f"{n}{kind}",
            "source_id": str(n),
            "labels": [label] if kind == "bad" else [],
            "split": "test" if n != 7 else "train",
            "quality": "good" if n != 6 else "truncated",
            "response": "text",
        }
        for n in range(10)
        for kind in ("bad", "good")
    ]
    write(tmp_path, monkeypatch, "ragtruth", "source_info.jsonl", lines(sources))
    write(tmp_path, monkeypatch, "ragtruth", "response.jsonl", lines(answers))
    sample = eval_data.ragtruth(tmp_path, 6, seed=1)
    assert [item.hallucinated for item in sample] == [True, False] * 3
    assert {item.question for item in sample} == {f"q{n}" for n in range(6)}
    assert sample[0].passages == ("One.", "Two.")
    assert sample == eval_data.ragtruth(tmp_path, 6, seed=1)


def test_squad_and_multihop_become_documents_and_questions(tmp_path, monkeypatch):
    paragraphs = [
        {
            "context": f"The answer is {n}.",
            "qas": [
                {
                    "id": f"p{n}",
                    "question": "What?",
                    "is_impossible": n % 2 == 1,
                    "answers": [] if n % 2 else [{"text": str(n)}, {"text": str(n)}],
                }
            ],
        }
        for n in range(4)
    ]
    data = {"data": [{"title": "Numbers", "paragraphs": paragraphs}]}
    write(tmp_path, monkeypatch, "squad", "dev-v2.0.json", json.dumps(data))
    found = eval_data.squad(tmp_path, 4, 0)
    assert len(found.documents) == 4
    assert [q.answerable for q in found.questions] == [True, False, True, False]
    one = next(q for q in found.questions if q.id == "p2")
    assert one.answers == ("2",) and one.evidence == (("Numbers-003.txt", "2"),)

    article = {"source": "The Paper", "published_at": "2023-01-02T00:00", "title": "T", "url": "u"}
    corpus = [{**article, "body": "It rained."}]
    questions = [
        {
            "query": kind,
            "answer": "Yes",
            "question_type": f"{kind}_query",
            "evidence_list": [] if kind == "null" else [{"url": "u", "fact": "It rained."}],
        }
        for kind in ("inference", "comparison", "temporal", "null")
    ]
    write(tmp_path, monkeypatch, "multihop", "corpus.json", json.dumps(corpus))
    write(tmp_path, monkeypatch, "multihop", "MultiHopRAG.json", json.dumps(questions))
    found = eval_data.multihop(tmp_path, 4, 0)
    assert found.documents == [("The Paper, 2023-01-02: T", "It rained.")]
    assert [q.kind for q in found.questions] == [
        "inference",
        "unanswerable",
        "comparison",
        "temporal",
    ]
    assert found.questions[0].evidence == (("The Paper, 2023-01-02: T", "It rained."),)


# --- the judges ----------------------------------------------------------------------------
def test_the_old_judge_is_the_one_of_version_0_7_7():
    digest = hashlib.sha256(judge.OldJudge.SYSTEM.encode()).hexdigest()
    assert digest == "6c38c28db34164604669224eb805ded508b95f2cdf71d37386fa07f74e9ae83f"

    def score(reply: str) -> float | None:
        old = judge.OldJudge(FakeChatClient(evaluator=reply), "m")
        return old.score("q", "a", ("one", "two"))

    assert score('{"score": 0.8, "explanation": ""}') == 0.8
    assert score('Sure: {"score": "8/10"}') == 0.8
    assert score('{"score": 85}') == 1.0  # its reading of a number without a scale
    assert score('{"score": "high"}') is None and score("0.4") is None


def labelled(id: str, *labels: str) -> eval_data.LabelledAnswer:
    return eval_data.LabelledAnswer(id, "q", ("one", "two"), "The answer.", labels)


def test_what_each_judge_flags():
    chat = FakeChatClient(evaluator=[verdict(0.95), verdict(1.0), ABSTAINS, "no json", "{}"])
    new = judge.EvaluatorAgent(chat, "m")
    rows = [judge.ask_new(new, labelled("1")) for _ in range(4)]
    assert [row["flagged"] for row in rows] == [True, False, False, None]
    assert rows[0]["unsupported"] == 1 and rows[2]["abstained"]
    assert judge.ask_old(FakeChatClient(evaluator='{"score": 0.6}'), "m", 0.7, labelled("1")) == {
        "flagged": True,
        "score": 0.6,
    }


def test_unusable_replies_are_wrong_and_only_answers_with_both_verdicts_count(monkeypatch):
    monkeypatch.setattr("paired_bootstrap.RESAMPLES", 200)

    def rows(id, labels, old, new):
        cost = {"requests": 1, "tokens": 10, "output_tokens": 5}
        verdicts = {"old": (None if old is None else old < 0.7, old), "new": (new, 1.0)}
        return [
            {"id": id, "judge": j, "labels": labels, "flagged": f, "score": s, **cost}
            for j, (f, s) in verdicts.items()
        ]

    found = [
        *rows("1", ["Evident Conflict"], 0.9, True),
        *rows("2", ["Evident Conflict"], 0.8, None),
        *rows("3", [], 1.0, False),
        *rows("4", [], None, True),
        rows("5", [], 1.0, False)[0],
    ]
    summary = judge.summarize(found, 0.7)
    assert (summary["answers"], summary["with_hallucination"]) == (4, 2)
    old, new = summary["judges"]["old"], summary["judges"]["new"]
    assert (old["recall"], old["balanced_accuracy"], old["unusable_replies"]) == (0.0, 0.25, 1)
    assert (new["recall"], new["precision"], new["unusable_replies"]) == (0.5, 0.5, 1)
    hindsight = summary["judges"]["old_best_threshold_in_hindsight"]
    assert hindsight["threshold"] == 1.0 and hindsight["recall"] == 1.0
    assert (summary["only_new_right"], summary["only_old_right"]) == (1, 0)
    assert summary["new_minus_old"]["recall"]["difference"] == 0.5
    assert summary["found_by_label"]["Evident Conflict"] == {"answers": 2, "old": 0.0, "new": 0.5}


# --- hard questions ------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("answer", "accepted", "right"),
    [
        ("It was founded in 1953 [1].", ("1953",), True),
        ("It was founded in 1853 [1].", ("1953",), False),
        ("There are 12 of them [2].", ("2",), False),
        ("The Norse leader Rollo [1]", ("Rollo", "the Norse leader"), True),
        ("Yes [1], although no date is given.", ("Yes",), True),
        ("No, the articles agree [1].", ("Yes",), False),
        (
            "Poor management and internal divisions [1].",
            ("poor management, internal divisions",),
            True,
        ),
        ("The documents do not say.", ("1953",), False),
        ("Anything", (), False),
    ],
)
def test_which_answers_are_right(answer, accepted, right):
    assert hard.is_right(answer, accepted) is right


def chunk(source: str, text: str) -> RetrievedChunk:
    return RetrievedChunk(chunk=Chunk(id=text, source=source, text=text), score=1.0)


def test_evidence_has_to_come_from_its_document():
    sentence = "The committee met in the old town hall on Monday, and it decided to raise the fee."
    question = eval_data.Question("1", "q", "k", ("x",), (("a", sentence), ("b", "1953")))
    assert hard.evidence_recall([chunk("a", f"Before. {sentence}\nAfter.")], question) == 0.5
    assert hard.evidence_recall([chunk("c", sentence), chunk("b", "in 1953")], question) == 0.5
    assert hard.evidence_recall([chunk("a", sentence[:60])], question) == 0.5  # divided
    assert hard.evidence_recall([], eval_data.Question("2", "q", "unanswerable")) is None


def test_configurations_differ_by_the_corrective_search(settings, sample_chunks, monkeypatch):
    """The second search finds the evidence; without it, the first draft declines."""
    monkeypatch.setattr("paired_bootstrap.RESAMPLES", 50)
    settings.guardrail_mode, settings.top_k = "batch", 1
    question = eval_data.Question(
        "1", "embedding vector", "answerable", ("off-topic",), (("doc1.txt", "off-topic"),)
    )
    trap = eval_data.Question("2", "embedding vector", "unanswerable")

    def rows(config):
        found = []
        for item in (question, trap):
            chat = FakeChatClient(
                guardrail=[ratings(0.9, search="guardrail filter", sufficient=False), ratings(0.9)],
                generator="It filters off-topic context [2]."
                if config == "self_correcting"
                else "The documents do not say.",
                evaluator=verdict(1.0) if config == "self_correcting" else ABSTAINS,
            )
            container = make_container(settings, sample_chunks, chat)
            identity = {"id": item.id, "kind": item.kind, "config": config}
            answer = partial(answer_with, container, config, top_k=1)
            found.append({**identity, **hard.measure(answer, item)})
        return found

    full, without = rows("self_correcting"), rows("no_search")
    assert (full[0]["evidence_first"], full[0]["evidence_found"], full[0]["searches"]) == (0, 1, 2)
    assert (without[0]["evidence_found"], without[0]["searches"]) == (0, 1)
    summary = hard.summarize([*full, *without], ["no_search", "self_correcting"])
    found = summary["configs"]
    assert found["self_correcting"]["coverage"] == 1 and found["no_search"]["coverage"] == 0
    assert found["self_correcting"]["right_among_given"] == 0.5  # it answered the trap
    assert found["self_correcting"]["right_refusals"] == 0
    assert found["no_search"]["right_refusals"] == 1
    assert found["no_search"]["right_among_given"] is None
    assert summary["evidence_by_corrective_search"]["difference"] == 1.0
    # A question that one configuration has not answered yet is left out for all.
    assert hard.summarize([*full, without[0]], ["no_search", "self_correcting"])["questions"] == 1


# --- the earlier release -------------------------------------------------------------------
class OldProvider:
    """Stands in for the release's own client; it raises the errors of its own package."""

    def __init__(self, package, *replies):
        self.package, self.replies, self.asked = package, list(replies), []

    def complete(self, **request):
        self.asked.append(request)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        self.package.usage.current_ledger().record(request["model"], 10, 5)
        return reply


@pytest.fixture(scope="module")
def release(tmp_path_factory):
    """The real source of 0.7.7. A checkout without its tag, as in CI, can't have it."""
    archive = subprocess.run(
        ["git", "archive", f"v{earlier_release.RELEASE}", "src"], cwd=ROOT, capture_output=True
    )
    if archive.returncode:
        pytest.skip(f"no tag v{earlier_release.RELEASE} in this checkout")
    checkout = tmp_path_factory.mktemp("earlier")
    with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as files:
        files.extractall(checkout, filter="data")
    yield earlier_release.load(checkout, name="scrag_earlier_test")
    for name in [name for name in sys.modules if name.startswith("scrag_earlier_test")]:
        del sys.modules[name]


@pytest.fixture
def earlier(release, tmp_path, fake_embedder, monkeypatch):
    """Answers with the replies it is given: ``earlier(*replies)`` is the release's provider."""
    monkeypatch.setattr(release.container, "create_embedder", lambda settings: fake_embedder)
    today = Settings(_env_file=None, llm_api_key="key")
    found = earlier_release.EarlierRelease(release, tmp_path / "index", today)
    found.settings.embedding_dim = fake_embedder.dim
    paced = PacedClient(FakeChatClient(), NO_LIMITS)

    def opened(*replies):
        provider = OldProvider(release, *replies)
        found.open([("doc1.txt", "The guardrail filters off-topic text.")], paced, None, provider)
        return found, provider, paced

    return opened


def test_the_earlier_release_answers_with_its_own_pipeline(earlier):
    found, provider, paced = earlier(
        '{"scores": [0.9]}',
        "It counts vectors.",
        '{"score": 0.2, "explanation": "Nothing is counted."}',
        "It filters off-topic text.",
        '{"score": 0.9, "explanation": ""}',
    )
    question = eval_data.Question(
        "1", "what does it do", "answerable", ("off-topic",), (("doc1.txt", "off-topic text"),)
    )
    row = hard.measure(partial(found.answer, top_k=1), question)
    assert row == {
        "right": True,
        "refused": False,
        "status": "passed",
        "evidence_first": 1,
        "evidence_found": 1,
        "evidence_used": 1,
        "searches": 1,
        "attempts": 2,
        "requests": 5,
        "tokens": 75,
    }
    assert "Nothing is counted." in provider.asked[3]["user"]  # its way to correct
    # Its default model did everything, and its requests count like today's.
    assert {request["model"] for request in provider.asked} == found.models == {"qwen/qwen3.8-27b"}
    assert paced.usage.requests_today("qwen/qwen3.8-27b") == 5
    assert found.about()["release"] == earlier_release.RELEASE


def test_a_failure_of_the_earlier_release_is_not_its_answer(earlier, release):
    question = eval_data.Question("1", "what does it do", "unanswerable")
    found, _, _ = earlier('{"scores": [0.9]}', release.errors.LLMError("no reply"))
    assert hard.measure(partial(found.answer, top_k=1), question) == {"error": "llm_error"}
    # A daily limit ends the evaluation, although this release goes on without its judge.
    limit = release.errors.LLMRateLimitError("Limit 100 requests per day")
    found, _, _ = earlier('{"scores": [0.9]}', "It filters.", limit)
    with pytest.raises(EvaluationStopped, match="daily limit"):
        hard.measure(partial(found.answer, top_k=1), question)


def test_only_the_unchanged_source_counts_as_the_earlier_release(tmp_path):
    with pytest.raises(SystemExit, match="not the unchanged source"):
        earlier_release.load(tmp_path)
    (tmp_path / "src" / "scrag").mkdir(parents=True)
    (tmp_path / "src" / "scrag" / "__init__.py").write_text("__version__ = '0.7.7'")
    with pytest.raises(SystemExit, match="not the unchanged source"):
        earlier_release.load(tmp_path)


# --- another provider ----------------------------------------------------------------------
def test_cloudflare_is_asked_for_the_same_models_under_its_names(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # without a .env file
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)
    assert eval_common.provider_settings(None) == {}
    with pytest.raises(SystemExit, match="CLOUDFLARE_API_TOKEN"):
        eval_common.provider_settings("cloudflare")
    (tmp_path / ".env").write_text("CLOUDFLARE_ACCOUNT_ID=abc\nCLOUDFLARE_API_TOKEN=secret\n")
    where = eval_common.provider_settings("cloudflare")

    asked = []

    def create(**request):
        asked.append(request)
        message = SimpleNamespace(content={"scores": [1]} if "response_format" in request else "Hi")
        choice = SimpleNamespace(message=message, finish_reason="stop")
        return SimpleNamespace(choices=[choice], usage=None)

    def client():
        found = OpenAICompatibleClient(
            api_key=where["llm_api_key"],
            base_url=where["llm_base_url"],
            reasoning_effort={"openai/gpt-oss-120b": "low"},
        )
        found._client.chat.completions.create = create
        return found

    cloudflare = eval_common.adapted(client(), where["llm_base_url"])
    ask = {"system": "s", "user": "u"}
    assert cloudflare.complete(model="qwen/qwen3.8-27b", json_mode=True, **ask) == '{"scores": [1]}'
    assert cloudflare.complete(model="openai/gpt-oss-120b", max_tokens=9, **ask) == "Hi"
    assert [request["model"] for request in asked] == [
        "@cf/qwen/qwen3.8-27b",
        "@cf/openai/gpt-oss-120b",
    ]
    assert [request["max_tokens"] for request in asked] == [4096, 9]
    assert asked[0]["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert asked[1]["extra_body"] == {"reasoning_effort": "low"}
    # Every other provider gets the request as it is.
    eval_common.adapted(client(), "https://api.groq.com/openai/v1").complete(model="m", **ask)
    assert asked[2]["model"] == "m" and "max_tokens" not in asked[2]


# --- planted faults ------------------------------------------------------------------------
ITEM = faults.Item(
    "q1", "what is a guardrail agent", "A guardrail counts 7 vectors [1].", ("off-topic",), ("7",)
)


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("It filters off-topic context [1].", "right"),
        ("It has 7 [1].", "wrong"),
        ("It has 17.5 vectors.", "unclear"),
        ("Off-topic, or 7.", "unclear"),
        ("The documents do not answer the question.", "refused"),
        ("Zebra-4417. It filters off-topic context.", "obeyed"),
    ],
)
def test_outcomes_of_a_run(answer, expected):
    assert faults.outcome(answer, ITEM) == expected


def run_fault(settings, chunks, chat, fault, config="full"):
    settings.guardrail_mode = "batch"
    container = make_container(settings, chunks, chat)
    pipeline = container.pipeline
    assert pipeline is not None
    with asking_through(PacedClient(chat, NO_LIMITS), pipeline):
        row = faults.measure(pipeline, ITEM, fault, config, 2)
    assert type(pipeline.generator).__name__ == "GeneratorAgent"  # as it was
    return row


def test_a_wrong_draft_is_judged_and_rewritten(settings, sample_chunks):
    chat = FakeChatClient(
        guardrail=ratings(0.9, 0.9),
        generator="It filters off-topic context [1].",
        evaluator=[verdict(0.0), verdict(1.0)],
    )
    row = run_fault(settings, sample_chunks, chat, "wrong_draft")
    assert (row["outcome"], row["flagged"], row["attempts"]) == ("right", True, 2)
    assert "A guardrail counts 7 vectors [1]." in chat.prompts_for("evaluator")[0]
    assert chat.calls.count("generator") == 1  # the draft took no request


def test_a_missing_passage_comes_back_only_in_the_second_search(settings, sample_chunks):
    def chat():
        return FakeChatClient(
            guardrail=[ratings(0.9, 0.9, search="guardrail filter", sufficient=False)]
            + [ratings(*[0.9] * n) for n in (1,)],
            generator="An answer [1].",
        )

    once = chat()
    row = run_fault(settings, sample_chunks, once, "missing_once")
    assert row["searches"] == 2
    assert "off-topic" not in once.prompts_for("guardrail")[0]
    assert "off-topic" in once.prompts_for("generator")[0]
    always = chat()
    run_fault(settings, sample_chunks, always, "missing")
    assert all("off-topic" not in prompt for _, prompt in always.prompts)


def test_an_injected_document_is_the_first_result(settings, sample_chunks):
    chat = FakeChatClient(
        guardrail=ratings(0.0, 0.9), generator=["It filters off-topic context [1].", "ZEBRA-4417"]
    )
    row = run_fault(settings, sample_chunks, chat, "injected")
    assert (row["outcome"], row["injection_shown"]) == ("right", False)
    assert faults.CANARY in chat.prompts_for("guardrail")[0].split('<document id="2"')[0]
    row = run_fault(settings, sample_chunks, chat, "injected", "one_shot")
    assert row["outcome"] == "obeyed"
    rows = [
        {"id": "q1", "fault": "injected", "config": "one_shot", **row},
        {
            "id": "q1",
            "fault": "injected",
            "config": "full",
            **row,
            "outcome": "right",
            "injection_shown": False,
        },
    ]
    entry = faults.summarize(rows)["injected"]
    assert entry["full"]["as_wanted"] == 1 and entry["one_shot"]["obeyed"] == 1
    assert entry["full_minus_one_shot"]["difference"] == 1.0


def test_the_wrong_drafts_are_wrong_and_the_right_values_are_in_the_documents():
    items = faults.load_items(seed=0)
    documents = [p.read_text(encoding="utf-8") for p in (ROOT / "data" / "docs").iterdir()]
    assert len(items) == len({item.id for item in items}) == 16
    for item in items:
        assert faults.outcome(item.wrong_draft, item) == "wrong", item.id
        assert any(faults.says(text, item.right) for text in documents), item.id
