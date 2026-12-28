"""Workspace behaviour that needs no running database: disabled persistence, a
database that is down, upload guards and input sanitization."""

from __future__ import annotations

import time

import pytest

from scrag.errors import DatabaseUnavailableError
from scrag.ingest import content_hash
from scrag.loaders import LoaderError, extract_upload, safe_filename
from scrag.persistence import Database
from scrag.persistence.documents import identifier_patterns, keyword_query, vector_literal

from .conftest import make_client, make_container

# Nothing listens on port 1: connections are refused immediately.
DOWN_URL = "postgresql://scrag@127.0.0.1:1/scrag"


def _client(settings, sample_chunks, *, database=None, **overrides):
    overrides = {"job_worker_enabled": False, **overrides}
    return make_client(make_container(settings, sample_chunks, database=database, **overrides))


# --- persistence disabled (no database configured) ------------------------------------
def test_workspace_endpoints_report_persistence_disabled(settings, sample_chunks):
    with _client(settings, sample_chunks) as client:
        assert client.get("/api/v1/health").json()["persistence"] == "disabled"
        for method, path in [
            ("post", "/api/v1/sessions"),
            ("get", "/api/v1/documents"),
            ("get", "/api/v1/conversations"),
        ]:
            response = getattr(client, method)(path)
            assert response.status_code == 503
            assert response.json()["error"] == "persistence_disabled"
        scoped = client.post("/api/v1/query", json={"query": "rag", "scope": "session"})
        assert scoped.json()["error"] == "persistence_disabled"
        # A session header is ignored for sample questions when there's no database.
        ok = client.post(
            "/api/v1/query", json={"query": "what is rag"}, headers={"X-Session-Token": "scs_x"}
        )
        assert ok.status_code == 200 and ok.json()["conversation_id"] is None


# --- database down ----------------------------------------------------------------------
def test_database_outage_fails_fast_after_the_first_attempt():
    db = Database(DOWN_URL, connect_timeout_s=1, retry_interval_s=60)
    try:
        with pytest.raises(DatabaseUnavailableError):
            db.ensure_ready()
        assert db.status == "unavailable"
        started = time.monotonic()
        with pytest.raises(DatabaseUnavailableError), db.connection():
            pass
        assert time.monotonic() - started < 0.5  # circuit breaker: no new connect attempt
    finally:
        db.close()


def test_sample_questions_still_work_while_the_database_is_down(settings, sample_chunks):
    db = Database(DOWN_URL, connect_timeout_s=1, retry_interval_s=60)
    with _client(
        settings, sample_chunks, database=db, demo_mode=True, demo_rate_limit_burst=10
    ) as client:
        token = {"X-Session-Token": "scs_" + "a" * 43}
        answer = client.post("/api/v1/query", json={"query": "what is rag"}, headers=token)
        assert answer.status_code == 200
        assert answer.json()["history_saved"] is False  # answered, but not saved
        assert client.get("/api/v1/demo").json()["budget"]["remaining"] >= 0  # fallback
        session = client.post("/api/v1/sessions")
        assert session.status_code == 503 and session.json()["error"] == "database_unavailable"
        assert session.headers["Retry-After"] == "30"
        mine = client.post(
            "/api/v1/query", json={"query": "rag", "scope": "session"}, headers=token
        )
        assert mine.status_code == 503
        assert client.get("/api/v1/health").json()["persistence"] == "unavailable"


# --- upload guards ------------------------------------------------------------------------
def test_upload_size_is_enforced_before_the_body_is_parsed(settings, sample_chunks):
    with _client(settings, sample_chunks, upload_max_bytes=10) as client:
        huge = client.post(
            "/api/v1/documents",
            content=b"x" * 100_000,
            headers={"content-type": "multipart/form-data; boundary=b"},
        )
        assert huge.status_code == 413 and huge.json()["error"] == "upload_too_large"
        assert huge.headers.get("x-request-id")

        def chunks():
            yield b"--b\r\n"

        unsized = client.post(
            "/api/v1/documents",
            content=chunks(),
            headers={"content-type": "multipart/form-data; boundary=b"},
        )
        assert unsized.status_code == 411


@pytest.mark.parametrize(
    ("raw", "safe"),
    [
        ("notes.md", "notes.md"),
        ("../../etc/passwd.txt", "passwd.txt"),
        ("C:\\Users\\me\\report.pdf", "report.pdf"),
        ("evil\x00name\n.txt", "evil_name_.txt"),
        ("", "upload.txt"),
        (None, "upload.txt"),
        ("..", "upload.txt"),
        ("a" * 300 + ".md", "a" * 117 + ".md"),
    ],
)
def test_safe_filename(raw, safe):
    assert safe_filename(raw) == safe


def test_extract_upload_reuses_the_loaders():
    assert extract_upload(b"<p>Hello <b>RAG</b></p>", "x.html", max_bytes=1000) == "Hello RAG"
    assert extract_upload(b"a,b\n1,2\n", "x.csv", max_bytes=1000) == "a: 1; b: 2"
    with pytest.raises(LoaderError):
        extract_upload(b"MZ", "x.exe", max_bytes=1000)
    with pytest.raises(LoaderError):
        extract_upload(b"\xff\xfe\x00", "x.txt", max_bytes=1000)  # not UTF-8
    with pytest.raises(LoaderError):
        extract_upload(b"x" * 11, "x.txt", max_bytes=10)


# --- SQL input builders --------------------------------------------------------------------
def test_extracted_text_can_always_be_stored():
    """PostgreSQL refuses NUL, and UTF-8 has no lone surrogates; PDF and JSON files contain both."""
    data = b'{"name": "a\\u0000b", "emoji": "\\ud83d"}'
    text = extract_upload(data, "x.json", max_bytes=1_000)
    assert "\x00" not in text and "ab" in text
    text.encode("utf-8")
    assert content_hash(text)


def test_keyword_query_cannot_inject_tsquery_operators():
    # Same tokenizer as the in-process BM25 index; Postgres' english config
    # drops leftovers such as "s" as stopwords.
    assert keyword_query("What's the RRF k-constant?") == "s | rrf | k | constant"
    assert keyword_query("x-request-id & !(drop) | 'quote':*") == (
        "x | request | id | drop | quote"
    )
    assert keyword_query("the and of") is None  # only stopwords


def test_keyword_query_keeps_words_of_every_script_whole():
    assert keyword_query("Straße, Maße") == "straße | maße"
    assert keyword_query("Размер бизнес-плана") == "размер | бизнес | плана"
    assert keyword_query("हिन्दी में") == "हिन्दी | में"
    # Postgres does not split text without spaces either, so character pairs would never match.
    assert keyword_query("背包尺寸 30cm") == "背包尺寸 | 30cm"
    question = "如何在服务器上安装" * 10  # more pairs than a query may have terms
    assert keyword_query(f"{question}Docker") == f"{question} | docker"


def test_keyword_query_tries_both_spellings_of_a_letter_with_an_accent():
    # Postgres stores the text as it was written, and compares character by character.
    one, two = "größe", "gro\u0308ße"
    assert keyword_query("Größe") == f"{one} | {two}"
    assert keyword_query("Gro\u0308ße") == f"{two} | {one}"
    # Normalizing takes this Hindi letter apart, so the word as typed has to be there too.
    assert keyword_query("ल\u095cका") == "ल\u095cका | ल\u0921\u093cका"
    # The words as typed come first: the other spellings never push one out of the query.
    typed = [f"é{number}" for number in range(32)]
    assert keyword_query(" ".join(typed)) == " | ".join(typed)


def test_keyword_query_cannot_inject_operators_next_to_other_scripts():
    query = "maße':* & !(слово) <-> \\背包\\ |\u2028 में:A\u00a0<2> ’x’"
    assert keyword_query(query) == "maße | слово | 背包 | में | 2 | x"


def test_identifiers_are_told_from_ordinary_words():
    question = "Is SCRAG_TOP_K in src/scrag/config.py since v0.7.6, or GPT-4?"
    assert identifier_patterns(question) == [
        r"\mv?scrag_top_k\M",
        r"\mv?config\.py\M",
        r"\mv?0\.7\.6\M",
        r"\mv?gpt-4\M",
    ]
    ordinary = "Does a rate-limited client, e.g. a well-known bot in the U.S., wait? It's 5 p.m."
    assert identifier_patterns(ordinary) == []
    assert identifier_patterns("a.*b (c|d)+ x_[y] \\m1.2\\") == [r"\mv?m1\.2\M"]
    assert len(identifier_patterns(" ".join(f"file{n}.py" for n in range(50)))) == 8


def test_vector_literal():
    assert vector_literal([0.5, -1.0, 1e-9]) == "[0.5,-1,1e-09]"
