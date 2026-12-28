"""Persistence against a real Postgres + pgvector (needs TEST_DATABASE_URL).

Acceptance criteria covered here:
* data survives a backend restart;
* tenant isolation: session A can't read session B's documents, chunks,
  conversations or jobs;
* a job interrupted by a restart (expired lease) resumes.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone

import pytest

from scrag.chunking import Chunker
from scrag.errors import (
    ClientQuotaExceededError,
    DemoBudgetExhaustedError,
    NotFoundError,
    SessionCapacityError,
    SessionQuotaExceededError,
    StorageFullError,
)
from scrag.ingest import content_hash
from scrag.persistence import (
    Database,
    JobHandler,
    JobQueue,
    JobWorker,
    PermanentJobError,
    PersistentClientQuota,
    PersistentDailyBudget,
    apply_migrations,
    build_persistence,
    current_version,
    rollback_migrations,
)
from scrag.persistence.budget import purge_client_counters
from scrag.persistence.documents import INGEST_JOB
from scrag.persistence.sessions import hash_token
from scrag.pipeline import NO_CONTEXT_ANSWER
from scrag.run_control import current_run

from .conftest import (
    TEST_DATABASE_URL,
    FakeChatClient,
    FakeEmbedder,
    make_client,
    make_container,
    verdict,
)

pytestmark = pytest.mark.postgres

GUARDRAIL_DOC = "A guardrail agent can filter off-topic context before generation."
PASS_EVAL = verdict(1.0)
EMBEDDING_DOC = "An embedding maps text to a vector; vector retrieval finds similar text."


def _persistence(settings, database, **overrides):
    for key, value in {"job_worker_enabled": False, **overrides}.items():
        setattr(settings, key, value)
    chunker = Chunker(chunk_size=settings.chunk_size, overlap=settings.chunk_overlap)
    return build_persistence(settings, embedder=FakeEmbedder(), chunker=chunker, database=database)


def _upload(p, session_id, text, filename="notes.md"):
    return p.documents.create(
        session_id,
        filename=filename,
        content=text,
        content_hash=content_hash(text),
        size_bytes=len(text),
    )


def _count(database, table):
    with database.connection() as conn:
        return conn.execute(f"SELECT count(*) AS n FROM scrag.{table}").fetchone()["n"]


# --- migrations ----------------------------------------------------------------------
def test_migrations_are_idempotent_and_reversible(database):
    with database.connection() as conn:
        assert current_version(conn) == 1
        assert apply_migrations(conn) == []  # already applied
        assert rollback_migrations(conn, target=0) == [1]
        gone = conn.execute("SELECT to_regclass('scrag.sessions') AS t").fetchone()["t"]
        assert gone is None
        assert apply_migrations(conn) == [1]
        assert current_version(conn) == 1


# --- sessions --------------------------------------------------------------------------
def test_session_token_is_hashed_and_authenticates(settings, database):
    p = _persistence(settings, database)
    record, token = p.sessions.create()
    assert token.startswith("scs_") and len(token) > 40
    assert p.sessions.authenticate(token).id == record.id
    for bad in (None, "", "garbage", token + "x", "scs_" + "a" * 200):
        assert p.sessions.authenticate(bad) is None
    with database.connection() as conn:
        stored = conn.execute("SELECT token_hash FROM scrag.sessions").fetchone()["token_hash"]
    assert bytes(stored) == hash_token(token) and token.encode() not in bytes(stored)


def test_expired_sessions_are_rejected_then_purged(settings, database):
    p = _persistence(settings, database)
    _, token = p.sessions.create()
    with database.connection() as conn:
        conn.execute("UPDATE scrag.sessions SET expires_at = now() - interval '1 second'")
    assert p.sessions.authenticate(token) is None
    assert p.sessions.purge_expired() == 1
    assert _count(database, "sessions") == 0


def test_live_session_cap_counts_only_unexpired_sessions(settings, database):
    p = _persistence(settings, database, persistence_max_sessions=2)
    first, _ = p.sessions.create()
    p.sessions.create()
    with pytest.raises(SessionCapacityError):
        p.sessions.create()
    with database.connection() as conn:
        conn.execute(
            "UPDATE scrag.sessions SET expires_at = now() - interval '1 second' WHERE id = %s",
            (first.id,),
        )
    p.sessions.create()  # an expired session no longer counts, even before it is purged
    assert _count(database, "sessions") == 3


def test_deleting_a_session_deletes_all_of_its_data(settings, database):
    p = _persistence(settings, database)
    session, _ = p.sessions.create()
    _upload(p, session.id, GUARDRAIL_DOC)
    p.worker.run_until_idle()
    p.conversations.append_turn(session.id, None, "q?", "a.", {})
    assert _count(database, "chunks") == 1 and _count(database, "messages") == 2

    deleted = p.sessions.delete(session.id)
    assert deleted is True
    for table in ("documents", "chunks", "conversations", "messages", "jobs"):
        assert _count(database, table) == 0, table


# --- documents and ingestion -------------------------------------------------------------
def test_upload_is_ingested_by_a_job_and_searchable(settings, database):
    p = _persistence(settings, database)
    session, _ = p.sessions.create()
    document, job_id = _upload(p, session.id, GUARDRAIL_DOC)
    assert document.status == "queued" and job_id is not None

    assert p.worker.run_until_idle() == 1
    ready = p.documents.get(session.id, document.id)
    assert ready.status == "ready" and ready.chunk_count == 1
    assert p.jobs.get(job_id).status == "succeeded"

    query = FakeEmbedder().embed(["guardrail filter"])[0]
    dense = p.documents.search_dense(session.id, query, 5, embedding_model=settings.embedding_model)
    assert [hit.filename for hit in dense] == ["notes.md"] and 0 < dense[0].score <= 1
    keyword = p.documents.search_keyword(session.id, "What does the guardrail do?", 5)
    assert [hit.document_id for hit in keyword] == [document.id]
    # Another embedding model's vectors are never compared with this one's.
    assert p.documents.search_dense(session.id, query, 5, embedding_model="other") == []


@pytest.mark.parametrize(
    ("text", "question"),
    [
        ("Die Größe steht auf dem Etikett.", "Welche Größe?"),
        ("Die Gro\u0308ße steht auf dem Etikett.", "Welche Größe?"),  # as some PDF files spell it
        ("Размер рюкзака указан на бирке.", "размер рюкзака"),
        ("ल\u095cका स्कूल जाता है।", "ल\u095cका"),
    ],
)
def test_keyword_search_finds_words_outside_a_to_z(settings, database, text, question):
    p = _persistence(settings, database)
    session, _ = p.sessions.create()
    document, _ = _upload(p, session.id, text)
    _upload(p, session.id, "Die Straße ist gesperrt. Доставка занимает два дня.")
    p.worker.run_until_idle()
    hits = p.documents.search_keyword(session.id, question, 5)
    assert [hit.document_id for hit in hits] == [document.id]


@pytest.mark.parametrize(
    ("text", "question"),
    [
        ("The limits are in config.py.", "What is in config.py?"),
        ("The limits are in src/scrag/config.py:12.", "What is in config.py?"),
        ("Version 0.7.6 reads large files.", "What changed in version 0.7.6?"),
        ("Tagged v0.7.6 in December.", "0.7.6"),
        ("Release 0.7.6 reads large files.", "v0.7.6"),
        ("The deadline is 2026-11-10.", "What happens on 2026-11-10?"),
        ("Set SCRAG_EVAL_THRESHOLD to 0.8.", "What does SCRAG_EVAL_THRESHOLD do?"),
        ("The parser is written in C++.", "C++"),
    ],
)
def test_keyword_search_finds_file_names_versions_and_settings(settings, database, text, question):
    p = _persistence(settings, database)
    session, _ = p.sessions.create()
    # Has the parts of all of them, and words that only look like them.
    _upload(
        p,
        session.id,
        "Version 10.7.65 has 0 changes on 7 of 6 pages. The config of the eval, my_config.pyx,"
        " sets a threshold for py files: threshold 7, threshold 6, threshold 0.",
    )
    document, _ = _upload(p, session.id, text)
    p.worker.run_until_idle()
    hits = p.documents.search_keyword(session.id, question, 5)
    assert hits and hits[0].document_id == document.id


def test_duplicate_upload_returns_the_existing_document(settings, database):
    p = _persistence(settings, database)
    session, _ = p.sessions.create()
    first, job = _upload(p, session.id, GUARDRAIL_DOC)
    again, no_job = _upload(p, session.id, GUARDRAIL_DOC, filename="copy.md")
    assert job is not None and no_job is None and again.id == first.id


def test_uploading_a_failed_document_again_starts_it_again(settings, database):
    p = _persistence(settings, database)
    session, _ = p.sessions.create()
    first, _ = _upload(p, session.id, "same text")
    p.documents.mark_failed(first.id, "worker stopped")
    again, job_id = _upload(p, session.id, "same text")
    assert job_id is not None and again.status == "queued" and again.error is None
    assert _count(database, "documents") == 1
    # The web UI sends a deletion seconds after the click: it must not hit the new upload.
    with pytest.raises(NotFoundError):
        p.documents.delete(session.id, first.id)
    assert p.documents.get(session.id, again.id).status == "queued"


def test_a_job_that_runs_again_leaves_a_finished_document_alone(settings, database):
    p = _persistence(settings, database)
    session, _ = p.sessions.create()
    document, _ = _upload(p, session.id, GUARDRAIL_DOC)
    p.worker.run_until_idle()
    # Its worker died after it had stored the chunks and before it could say so.
    job_id = p.jobs.enqueue(INGEST_JOB, {"document_id": str(document.id)}, session_id=session.id)
    assert p.documents.start_processing(document.id) is None
    p.worker.run_until_idle()
    assert p.jobs.get(job_id).result == {"skipped": "nothing left to do"}
    assert p.documents.get(session.id, document.id).status == "ready"


def test_characters_postgres_cannot_store_never_break_a_turn(settings, database):
    p = _persistence(settings, database)
    session, _ = p.sessions.create()
    conversation = p.conversations.append_turn(session.id, None, "a\x00b", "c\x00d \ud800", {})
    messages = p.conversations.get(session.id, conversation).messages
    assert [m.content for m in messages] == ["ab", "cd ?"]


def test_per_session_and_global_document_quotas(settings, database):
    p = _persistence(settings, database, session_max_documents=1, persistence_max_documents=2)
    a, _ = p.sessions.create()
    b, _ = p.sessions.create()
    c, _ = p.sessions.create()
    _upload(p, a.id, GUARDRAIL_DOC)
    with pytest.raises(SessionQuotaExceededError):
        _upload(p, a.id, EMBEDDING_DOC)
    _upload(p, b.id, EMBEDDING_DOC)
    with pytest.raises(StorageFullError):
        _upload(p, c.id, GUARDRAIL_DOC)


def test_an_upload_to_a_deleted_session_is_not_found(settings, database):
    p = _persistence(settings, database)
    session, _ = p.sessions.create()
    p.sessions.delete(session.id)
    with pytest.raises(NotFoundError):
        _upload(p, session.id, GUARDRAIL_DOC)


def test_too_long_document_fails_its_job_permanently(settings, database):
    p = _persistence(settings, database, document_max_chunks=1)
    session, _ = p.sessions.create()
    document, job_id = _upload(p, session.id, "rag retrieval " * 400)  # several chunks
    p.worker.run_until_idle()
    failed = p.documents.get(session.id, document.id)
    assert failed.status == "failed" and failed.error == "document_too_long"
    job = p.jobs.get(job_id)
    assert job.status == "failed" and job.attempts == 1  # permanent: no retries


def test_document_deleted_before_processing_is_skipped(settings, database):
    p = _persistence(settings, database)
    session, _ = p.sessions.create()
    document, job_id = _upload(p, session.id, GUARDRAIL_DOC)
    p.documents.delete(session.id, document.id)
    assert p.worker.run_until_idle() == 1
    job = p.jobs.get(job_id)
    assert job.status == "succeeded" and job.result == {"skipped": "nothing left to do"}
    assert _count(database, "chunks") == 0


# --- job queue semantics ---------------------------------------------------------------
def _queue_with(database, handler, *, max_attempts=3):
    queue = JobQueue(database, max_attempts=max_attempts, backoff_base_s=0)
    return queue, JobWorker(queue, {"test": handler}, lease_s=30)


def test_failed_job_is_retried_then_succeeds(database):
    calls = []

    def flaky(job):
        calls.append(job.attempts)
        if len(calls) == 1:
            raise RuntimeError("transient")
        return {"ok": True}

    queue, worker = _queue_with(database, JobHandler(run=flaky))
    job_id = queue.enqueue("test", {})
    assert worker.run_once() is True
    retrying = queue.get(job_id)
    assert retrying.status == "queued" and retrying.last_error == "RuntimeError: transient"
    assert worker.run_once() is True
    done = queue.get(job_id)
    assert done.status == "succeeded" and done.attempts == 2 and done.result == {"ok": True}
    assert calls == [1, 2]


def test_job_fails_after_max_attempts_and_runs_its_failure_hook(database):
    failures = []
    handler = JobHandler(
        run=lambda job: 1 / 0, on_failure=lambda job, exc, conn: failures.append(type(exc))
    )
    queue, worker = _queue_with(database, handler, max_attempts=2)
    job_id = queue.enqueue("test", {})
    worker.run_until_idle()
    job = queue.get(job_id)
    assert job.status == "failed" and job.attempts == 2
    assert failures == [ZeroDivisionError]


def test_permanent_error_skips_retries(database):
    def invalid(job):
        raise PermanentJobError("bad_input")

    queue, worker = _queue_with(database, JobHandler(run=invalid))
    job_id = queue.enqueue("test", {})
    worker.run_until_idle()
    job = queue.get(job_id)
    assert job.status == "failed" and job.attempts == 1 and job.last_error == "bad_input"


def test_job_interrupted_by_a_restart_resumes_after_its_lease_expires(database):
    runs = []
    queue, worker = _queue_with(database, JobHandler(run=lambda job: runs.append(job) or {}))
    job_id = queue.enqueue("test", {})

    # A previous process claimed the job and died mid-run.
    dead = queue.claim("dead-worker", lease_s=60)
    assert dead is not None and dead.id == job_id
    assert worker.run_once() is False  # the lease is still held

    with database.connection() as conn:  # time passes: the lease expires
        conn.execute("UPDATE scrag.jobs SET locked_until = now() - interval '1 second'")
    assert worker.run_once() is True
    job = queue.get(job_id)
    assert job.status == "succeeded" and job.attempts == 2 and len(runs) == 1
    # The dead worker can't overwrite the result if it comes back.
    assert queue.complete(dead, "dead-worker", {"late": True}) is False


def test_worker_thread_wakes_on_enqueue_and_processes(database):
    done = []
    queue = JobQueue(database, backoff_base_s=0)
    worker = JobWorker(queue, {"test": JobHandler(run=lambda job: done.append(job.id) or {})})
    worker.start()
    try:
        job_id = queue.enqueue("test", {})
        deadline = time.monotonic() + 10
        while not done and time.monotonic() < deadline:
            time.sleep(0.05)
    finally:
        worker.stop()
    assert done == [job_id]


# --- budget ----------------------------------------------------------------------------------
def test_daily_budget_survives_restarts_and_resets_daily(database):
    now = [datetime(2026, 11, 10, 12, tzinfo=timezone.utc)]
    first = PersistentDailyBudget(database, 3, now=lambda: now[0])
    first.consume(2)
    second = PersistentDailyBudget(database, 3, now=lambda: now[0])  # "after a restart"
    assert second.status()["remaining"] == 1
    second.consume()
    with pytest.raises(DemoBudgetExhaustedError):
        second.consume()
    second.refund()
    assert first.status()["remaining"] == 1
    now[0] += timedelta(days=1)
    assert first.status()["remaining"] == 3


def test_a_refund_after_midnight_goes_to_the_day_that_was_charged(database):
    now = [datetime(2026, 11, 10, 23, 59, tzinfo=timezone.utc)]
    budget = PersistentDailyBudget(database, 3, now=lambda: now[0])
    quota = PersistentClientQuota(database, 3, secret=b"key", now=lambda: now[0])
    budget_day, quota_day = budget.consume(2), quota.consume("a", 2)
    assert budget_day == quota_day == now[0].date()
    now[0] += timedelta(minutes=2)
    budget.consume()
    quota.consume("a")
    budget.refund(2, day=budget_day)
    quota.refund("a", 2, day=quota_day)
    assert budget.status()["remaining"] == 2 and quota.remaining("a") == 2
    now[0] -= timedelta(minutes=2)
    assert budget.status()["remaining"] == 3 and quota.remaining("a") == 3


# --- conversations -----------------------------------------------------------------------------
def test_conversation_turns_and_message_quota(settings, database):
    p = _persistence(settings, database)
    p.conversations.max_messages = 4
    session, _ = p.sessions.create()
    conv = p.conversations.append_turn(session.id, None, "What is RAG?", "An approach.", {"x": 1})
    assert p.conversations.append_turn(session.id, conv, "And BM25?", "Keywords.", {}) == conv
    assert p.conversations.append_turn(session.id, conv, "More?", "No.", {}) is None  # quota
    detail = p.conversations.get(session.id, conv)
    assert detail.title == "What is RAG?"
    assert [m.role for m in detail.messages] == ["user", "assistant", "user", "assistant"]
    assert detail.messages[1].metadata == {"x": 1}
    other, _ = p.sessions.create()
    with pytest.raises(NotFoundError):
        p.conversations.get(other.id, conv)


# --- API ----------------------------------------------------------------------------------------
def _app(settings, chat=None, samples=None, **overrides):
    """An app on its own Database instance (as a separate server process would be)."""
    database = Database(TEST_DATABASE_URL, retry_interval_s=0)
    overrides = {"job_worker_enabled": False, **overrides}
    container = make_container(settings, samples, chat, database=database, **overrides)
    return make_client(container), container


def _session(client):
    response = client.post("/api/v1/sessions")
    assert response.status_code == 201, response.text
    return {"X-Session-Token": response.json()["token"]}


def _upload_via_api(client, container, headers, text=GUARDRAIL_DOC, name="notes.md"):
    response = client.post(
        "/api/v1/documents", headers=headers, files={"file": (name, text.encode(), "text/plain")}
    )
    assert response.status_code == 202, response.text
    container.persistence.worker.run_until_idle()
    return response.json()


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/api/v1/query/stream", {"query": "What does the guardrail filter?"}),
        ("/api/v1/agent/run/stream", {"task": "What does the guardrail filter?"}),
    ],
)
def test_a_run_stopped_in_its_last_call_is_not_saved(settings, database, path, body):
    class Stopped(FakeChatClient):
        def complete(self, **kwargs):
            text = super().complete(**kwargs)
            if self.calls[-1] == "evaluator":  # the visitor hangs up while it is running
                run = current_run()
                while run._parent is not None:
                    run = run._parent
                run.cancel()
            return text

    chat = Stopped()
    client, container = _app(settings, chat)
    with client:
        me = _session(client)
        _upload_via_api(client, container, me)
        client.post(path, headers=me, json={**body, "scope": "session"})
        assert "evaluator" in chat.calls
        assert client.get("/api/v1/conversations", headers=me).json() == []


def test_api_session_upload_query_and_history(settings, database):
    client, container = _app(settings)
    with client:
        me = _session(client)
        upload = _upload_via_api(client, container, me)
        job = client.get(f"/api/v1/jobs/{upload['job_id']}", headers=me).json()
        assert job["status"] == "succeeded" and "payload" not in job
        docs = client.get("/api/v1/documents", headers=me).json()
        assert [(d["filename"], d["status"]) for d in docs] == [("notes.md", "ready")]

        ask = {"query": "What does the guardrail filter?", "scope": "session"}
        first = client.post("/api/v1/query", headers=me, json=ask).json()
        assert first["scope"] == "session" and first["history_saved"] is True
        assert {c["source"] for c in first["used_chunks"]} == {"notes.md"}
        conv = first["conversation_id"]
        second = client.post(
            "/api/v1/query", headers=me, json={**ask, "conversation_id": conv}
        ).json()
        assert second["conversation_id"] == conv

        listed = client.get("/api/v1/conversations", headers=me).json()
        assert [(c["id"], c["message_count"]) for c in listed] == [(conv, 4)]
        detail = client.get(f"/api/v1/conversations/{conv}", headers=me).json()
        assert detail["messages"][1]["metadata"]["sources"] == ["notes.md"]
        info = client.get("/api/v1/sessions/me", headers=me).json()
        assert info["usage"] == {"documents": 1, "conversations": 1, "messages": 4}

        deleted = client.delete("/api/v1/sessions/me", headers=me)
        assert deleted.status_code == 204
        gone = client.get("/api/v1/sessions/me", headers=me)
        assert gone.status_code == 401 and gone.json()["error"] == "session_required"


def test_api_a_follow_up_is_understood_from_the_saved_conversation(settings, database):
    chat = FakeChatClient(rewriter="What does the guardrail filter?")
    client, container = _app(settings, chat)
    with client:
        me = _session(client)
        _upload_via_api(client, container, me)
        ask = {"query": "What is a guardrail?", "scope": "session"}
        first = client.post("/api/v1/query", headers=me, json=ask).json()
        follow_up = {
            "query": "What does it filter?",
            "scope": "session",
            "conversation_id": first["conversation_id"],
            "history": [{"question": "ignored", "answer": "ignored"}],  # the saved one counts
        }
        second = client.post("/api/v1/query", headers=me, json=follow_up).json()
        assert second["standalone_question"] == "What does the guardrail filter?"
        prompt = chat.prompts_for("rewriter")[0]
        assert "What is a guardrail?" in prompt and "ignored" not in prompt

        # A reopened conversation has everything that was shown with the answer.
        path = f"/api/v1/conversations/{first['conversation_id']}"
        saved = client.get(path, headers=me).json()["messages"][3]
        assert saved["content"] == second["answer"]
        shown = saved["metadata"]["response"]
        assert shown["used_chunks"] == second["used_chunks"]
        assert shown["attempt_history"] == second["attempt_history"]
        assert shown["standalone_question"] == second["standalone_question"]


def test_api_a_cited_passage_can_be_shown_in_its_document(settings, database):
    client, container = _app(settings)
    with client:
        me, other = _session(client), _session(client)
        text = "# Rules\n\n" + "\n\n".join(f"Rule {i}: the guardrail filters." for i in range(90))
        doc = _upload_via_api(client, container, me, text, "rules.md")["document"]["id"]
        path = f"/api/v1/documents/{doc}/content"
        body = client.get(path, headers=me).json()
        assert body == {"id": doc, "filename": "rules.md", "content": text}
        ask = {"query": "What does rule 80 say?", "scope": "session"}
        chunks = client.post("/api/v1/search", headers=me, json=ask).json()["chunks"]
        assert chunks and all(chunk["text"] in text for chunk in chunks)
        assert client.get(path, headers=other).status_code == 404


def test_api_a_conversation_can_be_renamed(settings, database):
    client, container = _app(settings)
    with client:
        me, other = _session(client), _session(client)
        _upload_via_api(client, container, me)
        ask = {"query": "What is RAG?", "scope": "session"}
        turn = client.post("/api/v1/query", headers=me, json=ask).json()
        path = f"/api/v1/conversations/{turn['conversation_id']}"
        renamed = client.patch(path, headers=me, json={"title": "  My \n notes "})
        assert renamed.status_code == 200, renamed.text
        assert (renamed.json()["title"], renamed.json()["message_count"]) == ("My notes", 2)
        assert client.get(path, headers=me).json()["title"] == "My notes"
        assert client.patch(path, headers=other, json={"title": "Mine"}).status_code == 404
        for title in ("", "   ", "x" * 121):
            assert client.patch(path, headers=me, json={"title": title}).status_code == 422


def test_api_an_agent_run_is_part_of_the_conversation(settings, database):
    plan = {"steps": [{"tool": "document_search", "input": {"query": "rag"}, "purpose": "p"}]}
    chat = FakeChatClient(
        rewriter="What does the guardrail filter?",
        generator=["A filter [1].", json.dumps(plan), "Chunks [1]."],
    )
    client, container = _app(settings, chat)
    with client:
        me = _session(client)
        _upload_via_api(client, container, me)
        ask = {"query": "What is a guardrail?", "scope": "session"}
        first = client.post("/api/v1/query", headers=me, json=ask)
        conversation = first.json()["conversation_id"]
        run = client.post(
            "/api/v1/agent/run",
            headers=me,
            json={
                "task": "What does it filter?",
                "scope": "session",
                "conversation_id": conversation,
            },
        ).json()
        assert run["conversation_id"] == conversation and run["history_saved"] is True
        path = f"/api/v1/conversations/{conversation}"
        messages = client.get(path, headers=me).json()["messages"]
    assert [m["content"] for m in messages[2:]] == ["What does it filter?", "Chunks [1]."]
    assert messages[1]["metadata"]["kind"] == "query"
    assert messages[3]["metadata"]["kind"] == "agent"
    shown = messages[3]["metadata"]["agent"]
    assert shown["evidence"] == run["evidence"] and shown["verification"] == run["verification"]
    assert shown["standalone_question"] == "What does the guardrail filter?"


@pytest.mark.parametrize(("path", "field"), [("query", "query"), ("agent/run", "task")])
def test_api_a_question_with_a_nul_character_is_saved(
    settings, sample_chunks, database, path, field
):
    # Postgres refuses it in text and in JSON, and the metadata of an answer repeats the question.
    client, _ = _app(settings, samples=sample_chunks)
    with client:
        me = _session(client)
        asked = client.post(f"/api/v1/{path}", headers=me, json={field: "what is\x00 rag"})
        assert asked.status_code == 200, asked.text
        assert asked.json()["history_saved"] is True
        saved = client.get(f"/api/v1/conversations/{asked.json()['conversation_id']}", headers=me)
    question, answer = saved.json()["messages"]
    assert question["content"] == "what is rag" and answer["content"] == asked.json()["answer"]
    assert answer["metadata"]["scope"] == "samples"


def test_api_an_answer_survives_the_deletion_of_its_session(settings, database):
    client, container = _app(settings)
    with client:
        me = _session(client)
        _upload_via_api(client, container, me)
        original = container.pipeline.run

        def run_while_the_session_is_deleted(*args, **kwargs):
            deleted = client.delete("/api/v1/sessions/me", headers=me)
            assert deleted.status_code == 204
            return original(*args, **kwargs)

        container.pipeline.run = run_while_the_session_is_deleted
        ask = {"query": "guardrail?", "scope": "session"}
        response = client.post("/api/v1/query", headers=me, json=ask)
    assert response.status_code == 200, response.text
    assert response.json()["answer"] and response.json()["history_saved"] is False


def test_a_long_conversation_shows_its_latest_messages(settings, database):
    p = _persistence(settings, database)
    session, _ = p.sessions.create()
    conversation = None
    for i in range(6):
        conversation = p.conversations.append_turn(session.id, conversation, f"q{i}", f"a{i}", {})
    detail = p.conversations.get(session.id, conversation, message_limit=4)
    assert [m.content for m in detail.messages] == ["q4", "a4", "q5", "a5"]
    assert detail.message_count == 12
    assert p.conversations.recent_turns(session.id, conversation, limit=2) == [
        ("q4", "a4"),
        ("q5", "a5"),
    ]


def test_api_sessions_are_isolated_from_each_other(settings, database):
    client, container = _app(settings)
    with client:
        alice, bob = _session(client), _session(client)
        upload = _upload_via_api(client, container, alice)
        doc_id, job_id = upload["document"]["id"], upload["job_id"]
        conv = client.post(
            "/api/v1/query", headers=alice, json={"query": "guardrail?", "scope": "session"}
        ).json()["conversation_id"]

        assert client.get("/api/v1/documents", headers=bob).json() == []
        for method, path in [
            ("get", f"/api/v1/documents/{doc_id}"),
            ("delete", f"/api/v1/documents/{doc_id}"),
            ("get", f"/api/v1/jobs/{job_id}"),
            ("get", f"/api/v1/conversations/{conv}"),
            ("delete", f"/api/v1/conversations/{conv}"),
        ]:
            response = getattr(client, method)(path, headers=bob)
            assert response.status_code == 404, (method, path)
            assert response.json()["error"] == "not_found"
        # Bob can't append to Alice's conversation either.
        hijack = client.post(
            "/api/v1/query",
            headers=bob,
            json={"query": "guardrail?", "scope": "session", "conversation_id": conv},
        )
        assert hijack.status_code == 404
        # Bob's searches never see Alice's chunks.
        found = client.post(
            "/api/v1/search", headers=bob, json={"query": "guardrail filter", "scope": "session"}
        ).json()
        assert found["chunks"] == []
        answer = client.post(
            "/api/v1/query", headers=bob, json={"query": "guardrail filter", "scope": "session"}
        ).json()
        assert answer["answer"] == NO_CONTEXT_ANSWER and answer["used_chunks"] == []
        # Alice's data is untouched.
        assert client.get(f"/api/v1/documents/{doc_id}", headers=alice).status_code == 200


def test_api_data_survives_a_backend_restart(settings, database):
    first, container = _app(settings)
    with first:
        me = _session(first)
        _upload_via_api(first, container, me)
        conv = first.post(
            "/api/v1/query", headers=me, json={"query": "guardrail?", "scope": "session"}
        ).json()["conversation_id"]
    # A new process: new container, new connection pool, same database.
    second, _ = _app(settings)
    with second:
        assert second.get("/api/v1/sessions/me", headers=me).status_code == 200
        docs = second.get("/api/v1/documents", headers=me).json()
        assert [d["status"] for d in docs] == ["ready"]
        assert [c["id"] for c in second.get("/api/v1/conversations", headers=me).json()] == [conv]
        again = second.post(
            "/api/v1/query", headers=me, json={"query": "guardrail filter", "scope": "session"}
        ).json()
        assert {c["source"] for c in again["used_chunks"]} == {"notes.md"}


def test_api_scope_all_fuses_uploads_with_the_sample_corpus(settings, database, sample_chunks):
    client, container = _app(settings, samples=sample_chunks)
    with client:
        me = _session(client)
        _upload_via_api(client, container, me, text=GUARDRAIL_DOC, name="mine.md")
        body = client.post(
            "/api/v1/search",
            headers=me,
            json={"query": "guardrail filter context", "scope": "all", "top_k": 4},
        ).json()
    assert body["retrieval_mode"] == "session+samples"
    sources = [c["source"] for c in body["chunks"]]
    assert "mine.md" in sources and any(s.startswith("doc") for s in sources)


def test_api_refuses_an_upload_that_its_loader_cannot_finish(settings, database):
    client, _ = _app(settings)
    wide = b"h" * 20_000 + b",k\n" + b"x,1\n" * 500  # 22 KB, 10 million characters as text
    number = b'{"a": ' + b"9" * 5_000 + b"}"  # more digits than Python converts
    with client:
        me = _session(client)
        for name, data, status, error in [
            ("wide.csv", wide, 413, "document_too_long"),
            ("number.json", number, 422, "unreadable_document"),
        ]:
            refused = client.post("/api/v1/documents", headers=me, files={"file": (name, data)})
            assert (refused.status_code, refused.json()["error"]) == (status, error)
        assert client.get("/api/v1/documents", headers=me).json() == []


def test_api_upload_validation(settings, database):
    client, container = _app(settings, upload_max_bytes=200, session_max_documents=1)
    with client:
        me = _session(client)

        def post(name, data):
            return client.post("/api/v1/documents", headers=me, files={"file": (name, data)})

        assert post("tool.exe", b"MZ").json()["error"] == "unsupported_file_type"
        assert post("big.txt", b"rag " * 100).status_code == 413
        assert post("empty.txt", b"   ").json()["error"] == "unreadable_document"
        assert post("bad.json", b"{not json").json()["error"] == "unreadable_document"
        # Content sniffing: the bytes must match the extension.
        assert post("fake.pdf", b"plain text").json()["error"] == "unreadable_document"
        assert post("fake.docx", b"plain text").json()["error"] == "unreadable_document"
        assert post("binary.txt", b"rag\x00\x01").json()["error"] == "unreadable_document"
        assert post("../../etc/ok.txt", b"rag retrieval").status_code == 202
        listed = client.get("/api/v1/documents", headers=me).json()
        assert [d["filename"] for d in listed] == ["ok.txt"]  # path stripped
        quota = post("second.txt", b"vector embedding")
        assert quota.status_code == 409 and quota.json()["error"] == "session_quota_exceeded"
        dup = post("same.txt", b"rag retrieval")
        assert dup.status_code == 200 and dup.json()["duplicate"] is True


def test_api_worker_thread_ingests_uploads(settings, database):
    client, _ = _app(settings, job_worker_enabled=True)
    with client:
        me = _session(client)
        response = client.post(
            "/api/v1/documents", headers=me, files={"file": ("n.md", GUARDRAIL_DOC.encode())}
        )
        job_id = response.json()["job_id"]
        deadline = time.monotonic() + 15
        status = None
        while time.monotonic() < deadline:
            status = client.get(f"/api/v1/jobs/{job_id}", headers=me).json()["status"]
            if status == "succeeded":
                break
            time.sleep(0.1)
    assert status == "succeeded"


def test_api_demo_budget_is_persisted(settings, database, sample_chunks):
    client, container = _app(
        settings, samples=sample_chunks, demo_mode=True, demo_rate_limit_burst=20
    )
    with client:
        answered = client.post("/api/v1/query", json={"query": "what is rag", "use_cache": False})
        assert answered.status_code == 200, answered.text
        remaining = client.get("/api/v1/demo").json()["budget"]["remaining"]
    assert isinstance(container.budget, PersistentDailyBudget)
    with database.connection() as conn:
        rows = conn.execute("SELECT subject, used FROM scrag.usage_counters").fetchall()
    counters = {row["subject"]: row["used"] for row in rows}
    global_used = counters.pop("demo:live_runs")
    assert global_used == 1
    assert remaining == settings.demo_daily_query_budget - 1
    # The visitor's share was charged too, in Postgres, under a hashed key.
    assert isinstance(container.client_quota, PersistentClientQuota)
    assert list(counters.values()) == [1]
    assert all(subject.startswith("client:") for subject in counters)


def test_api_refuses_sessions_past_the_live_cap(settings, database):
    client, _ = _app(settings, persistence_max_sessions=1)
    with client:
        _session(client)
        full = client.post("/api/v1/sessions")
    assert full.status_code == 503
    assert full.json()["error"] == "session_capacity"
    assert full.headers["Retry-After"] == "3600"


DEMO = {
    "demo_mode": True,
    "demo_rate_limit_burst": 50,
    "forwarded_ip_header": "x-forwarded-for",
}


def test_api_demo_limits_the_sessions_a_client_starts_in_a_day(settings, database):
    client, container = _app(settings, demo_client_daily_sessions=1, **DEMO)
    me, other = {"X-Forwarded-For": "203.0.113.9"}, {"X-Forwarded-For": "198.51.100.1"}
    container.persistence.sessions.max_live = 0
    with client:
        full = client.post("/api/v1/sessions", headers=me)
        assert full.json()["error"] == "session_capacity"  # and doesn't count
        container.persistence.sessions.max_live = None
        assert client.post("/api/v1/sessions", headers=me).status_code == 201
        refused = client.post("/api/v1/sessions", headers=me)
        assert client.post("/api/v1/sessions", headers=other).status_code == 201
    assert refused.status_code == 429
    assert refused.json()["error"] == "client_session_quota_exceeded"
    assert 0 < int(refused.headers["Retry-After"]) <= 24 * 3600
    with database.connection() as conn:
        rows = conn.execute("SELECT subject, used FROM scrag.usage_counters").fetchall()
    assert [row["used"] for row in rows] == [1, 1]
    assert all(row["subject"].startswith("client:sessions:") for row in rows)
    assert not any("203.0.113" in row["subject"] for row in rows)


def test_api_demo_limits_the_uploads_of_a_client_across_its_sessions(settings, database):
    client, container = _app(settings, demo_client_daily_uploads=2, **DEMO)
    with client:

        def post(headers, name, data):
            return client.post("/api/v1/documents", headers=headers, files={"file": (name, data)})

        first, second = _session(client), _session(client)
        assert post(first, "empty.txt", b"  ").status_code == 422
        assert post(first, "a.txt", b"rag retrieval").status_code == 202
        assert post(first, "copy.txt", b"rag retrieval").status_code == 200  # nothing new
        document = post(second, "b.txt", b"vector embedding").json()["document"]
        # Deleting a document makes room in the session, not in the day.
        path = f"/api/v1/documents/{document['id']}"
        deleted = client.delete(path, headers=second)
        assert deleted.status_code == 204
        refused = post(second, "c.txt", b"guardrail agent")
    assert refused.status_code == 429
    assert refused.json()["error"] == "client_upload_quota_exceeded"
    assert 0 < int(refused.headers["Retry-After"]) <= 24 * 3600


def test_api_without_demo_mode_has_no_daily_limits(settings, database):
    client, _ = _app(settings, demo_client_daily_sessions=1)
    with client:
        _session(client)
        _session(client)


def test_api_an_upload_to_a_session_deleted_meanwhile_is_not_found(settings, database):
    client, container = _app(settings, demo_client_daily_uploads=1, **DEMO)
    documents = container.persistence.documents
    create = documents.create
    with client:
        me = _session(client)

        def create_after_the_deletion(session_id, **kwargs):
            container.persistence.sessions.delete(session_id)
            return create(session_id, **kwargs)

        documents.create = create_after_the_deletion
        response = client.post(
            "/api/v1/documents", headers=me, files={"file": ("n.md", GUARDRAIL_DOC.encode())}
        )
        assert response.status_code == 404 and response.json()["error"] == "not_found"
        documents.create = create
        _upload_via_api(client, container, _session(client))  # the failed one doesn't count


def test_api_a_private_server_keeps_its_sessions_for_the_operator(settings, database):
    """The two credentials travel side by side: neither replaces the other."""
    client, container = _app(settings, api_auth_token="op-secret")
    operator = {"Authorization": "Bearer op-secret"}
    file = {"file": ("notes.md", GUARDRAIL_DOC.encode(), "text/plain")}
    with client:
        assert client.post("/api/v1/sessions").json()["error"] == "unauthorized"
        assert _count(database, "sessions") == 0

        token = client.post("/api/v1/sessions", headers=operator).json()["token"]
        me = {"X-Session-Token": token}
        assert client.post("/api/v1/documents", headers=me, files=file).status_code == 401
        assert _count(database, "documents") == 0
        alone = client.post("/api/v1/documents", headers=operator, files=file)
        assert alone.status_code == 401 and alone.json()["error"] == "session_required"

        both = {**me, **operator}
        _upload_via_api(client, container, both)
        ask = {"query": "What does the guardrail filter?", "scope": "session"}
        answer = client.post("/api/v1/query", headers=both, json=ask).json()
        assert answer["history_saved"] is True
        history = f"/api/v1/conversations/{answer['conversation_id']}"
        assert client.get(history, headers=me).json()["error"] == "unauthorized"
        assert len(client.get(history, headers=both).json()["messages"]) == 2


def test_api_admin_stats_needs_the_operator(settings, database):
    client, _ = _app(settings, demo_mode=True, api_auth_token="op-secret")
    with client:
        _session(client)
        assert client.get("/api/v1/admin/stats").status_code == 401
        stats = client.get("/api/v1/admin/stats", headers={"X-API-Key": "op-secret"}).json()
    assert stats["sessions"] == 1 and stats["database"] == "ok"


def test_api_agent_can_search_only_the_sessions_uploads(settings, database):
    plan = json.dumps({"steps": [{"tool": "document_search", "input": {"query": "guardrail"}}]})
    chat = FakeChatClient(generator=[plan, "It filters context [1]."], evaluator=PASS_EVAL)
    client, container = _app(settings, chat=chat)
    with client:
        me = _session(client)
        _upload_via_api(client, container, me, text=GUARDRAIL_DOC, name="mine.md")
        body = client.post(
            "/api/v1/agent/run",
            headers=me,
            json={"task": "What is a guardrail?", "scope": "session"},
        ).json()
        anonymous = client.post(
            "/api/v1/agent/run", json={"task": "What is a guardrail?", "scope": "session"}
        )
    assert body["status"] == "completed"
    hits = body["steps"][0]["call"]["output"]
    assert [h["source"] for h in hits] == ["mine.md"]
    # The session's tools are read-only: no reindex tool was offered to the planner.
    assert "reindex_documents" not in chat.prompts_for("generator")[0]
    assert anonymous.status_code == 401


def test_client_quota_survives_restarts_and_stores_no_address(database):
    day = [datetime(2026, 11, 11, 12, 0, tzinfo=timezone.utc)]
    quota = PersistentClientQuota(database, 2, secret=b"test-key", now=lambda: day[0])
    quota.consume("203.0.113.9")
    # A restarted process (the free instance after a sleep) sees the same count.
    restarted = PersistentClientQuota(database, 2, secret=b"test-key", now=lambda: day[0])
    restarted.consume("203.0.113.9")
    with pytest.raises(ClientQuotaExceededError) as info:
        restarted.consume("203.0.113.9")
    assert int(info.value.headers["Retry-After"]) == 12 * 3600  # until midnight UTC
    assert restarted.remaining("198.51.100.1") == 2  # another client is unaffected
    restarted.refund("203.0.113.9")
    assert restarted.remaining("203.0.113.9") == 1

    with database.connection() as conn:
        rows = conn.execute("SELECT subject FROM scrag.usage_counters").fetchall()
    subjects = [row["subject"] for row in rows]
    assert subjects == [restarted.subject("203.0.113.9")]
    assert subjects[0].startswith("client:") and "203.0.113" not in subjects[0]
    assert PersistentClientQuota(database, 2, secret=b"other").subject("203.0.113.9") != subjects[0]

    day[0] += timedelta(days=2)  # a new day: a fresh share, and old counters are purged
    assert restarted.remaining("203.0.113.9") == 2
    assert purge_client_counters(database, today=day[0].date()) == 1
