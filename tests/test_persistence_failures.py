"""Concurrent transactions, broken connections and crashed workers, against a real
Postgres (needs TEST_DATABASE_URL)."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import psycopg
import pytest

from scrag.errors import DatabaseUnavailableError
from scrag.persistence import Database, JobHandler, JobQueue, JobWorker

from .conftest import FAKE_DIM, TEST_DATABASE_URL, FakeEmbedder
from .test_persistence import GUARDRAIL_DOC, _count, _persistence, _upload

pytestmark = pytest.mark.postgres

LOCK_SESSION = "SELECT 1 FROM scrag.sessions WHERE id = %s FOR UPDATE"
LOCK_DOCUMENT = "SELECT 1 FROM scrag.documents WHERE id = %s FOR UPDATE"


@pytest.fixture
def strict():
    """A database whose circuit breaker, once tripped, stays open for the whole test."""
    db = Database(TEST_DATABASE_URL, retry_interval_s=60)
    yield db
    db.close()


@pytest.fixture
def rival(database):
    """Another client's connection. It never gives up first in a deadlock."""
    with psycopg.connect(TEST_DATABASE_URL) as conn:
        conn.execute("SET deadlock_timeout = '30s'")
        conn.commit()
        yield conn
        conn.rollback()


def _wait_until(condition, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def _blocked_by(database, conn):
    """Is another connection waiting for a lock that ``conn`` holds?"""
    with database.connection() as watcher:
        row = watcher.execute(
            "SELECT EXISTS (SELECT 1 FROM pg_stat_activity"
            " WHERE %s = ANY(pg_blocking_pids(pid))) AS yes",
            (conn.info.backend_pid,),
        ).fetchone()
    return row["yes"]


def _expire_leases(database):
    with database.connection() as conn:
        conn.execute("UPDATE scrag.jobs SET locked_until = now() - interval '1 second'")


# --- circuit breaker and retries ---------------------------------------------------------
def test_a_failed_transaction_does_not_mark_the_database_down(settings, database, strict, rival):
    p = _persistence(settings, database)
    a, b = p.sessions.create()[0].id, p.sessions.create()[0].id
    rival.execute(LOCK_SESSION, (a,))
    with ThreadPoolExecutor(1) as pool:
        with pytest.raises(DatabaseUnavailableError, match="deadlock"), strict.connection() as conn:
            conn.execute("SET LOCAL deadlock_timeout = '10ms'")
            conn.execute(LOCK_SESSION, (b,))
            waiting = pool.submit(rival.execute, LOCK_SESSION, (b,))
            _wait_until(lambda: _blocked_by(database, conn))
            conn.execute(LOCK_SESSION, (a,))
        waiting.result(10)
    with pytest.raises(DatabaseUnavailableError, match="lock timeout"), strict.connection() as conn:
        conn.execute("SET LOCAL lock_timeout = '10ms'")
        conn.execute(LOCK_SESSION, (a,))
    assert strict.status == "ok"
    with strict.connection() as conn:  # not refused by the breaker
        conn.execute("SELECT 1")


def test_a_broken_connection_marks_the_database_down(database, strict):
    with pytest.raises(DatabaseUnavailableError), strict.connection() as conn:
        conn.execute("SELECT pg_terminate_backend(pg_backend_pid())")
    assert strict.status == "unavailable"
    with pytest.raises(DatabaseUnavailableError, match="retrying shortly"), strict.connection():
        pass


def test_a_transaction_that_loses_a_deadlock_is_repeated(settings, database, strict, rival):
    p = _persistence(settings, strict)
    session, _ = p.sessions.create()
    document, _ = _upload(p, session.id, GUARDRAIL_DOC)
    p.documents.mark_failed(document.id, "processing_failed")
    rival.execute(LOCK_DOCUMENT, (document.id,))
    with ThreadPoolExecutor(1) as pool:
        upload = pool.submit(_upload, p, session.id, GUARDRAIL_DOC)  # locks the session first
        _wait_until(lambda: _blocked_by(database, rival))
        rival.execute(LOCK_SESSION, (session.id,))  # the upload gives way
        rival.commit()
        again, job_id = upload.result(10)
    assert again.id == document.id and again.status == "queued" and job_id is not None
    assert strict.status == "ok"


@pytest.mark.parametrize("write", ["store_chunks", "fail"])
def test_the_worker_locks_the_session_before_its_document(settings, database, rival, write):
    p = _persistence(settings, database)
    session, _ = p.sessions.create()
    document, _ = _upload(p, session.id, GUARDRAIL_DOC)
    job = p.jobs.claim("worker", 60)
    vectors = FakeEmbedder().embed([GUARDRAIL_DOC])
    assert vectors.shape == (1, FAKE_DIM)

    def store():
        return p.documents.store_chunks(document.id, ["text"], vectors, embedding_model="m")

    def fail():
        return p.jobs.fail(
            job,
            "worker",
            "error",
            permanent=True,
            on_failed=lambda conn: p.documents.mark_failed(document.id, "error", conn=conn),
        )

    rival.execute(LOCK_SESSION, (session.id,))
    rival.execute("SET LOCAL lock_timeout = '500ms'")
    with ThreadPoolExecutor(1) as pool:
        writing = pool.submit({"store_chunks": store, "fail": fail}[write])
        _wait_until(lambda: _blocked_by(database, rival))
        # The deletion needs the document and the job as well: nobody may hold them now.
        rival.execute("DELETE FROM scrag.sessions WHERE id = %s", (session.id,))
        rival.commit()
        assert writing.result(10) is None  # everything is gone
    assert _count(database, "chunks") == 0


# --- crashed and slow workers ----------------------------------------------------------------
def test_a_job_and_its_document_fail_together_or_not_at_all(settings, database):
    p = _persistence(settings, database, document_max_chunks=1)
    session, _ = p.sessions.create()
    document, job_id = _upload(p, session.id, "rag retrieval " * 400)  # several chunks
    mark_failed = p.documents.mark_failed

    def crash(*args, **kwargs):
        raise DatabaseUnavailableError("the connection broke")

    p.documents.mark_failed = crash
    with pytest.raises(DatabaseUnavailableError):
        p.worker.run_once()
    p.documents.mark_failed = mark_failed
    assert p.jobs.get(job_id).status == "running"  # so it is picked up again
    assert p.documents.get(session.id, document.id).status == "processing"

    _expire_leases(database)
    p.worker.run_until_idle()
    assert p.jobs.get(job_id).status == "failed"
    failed = p.documents.get(session.id, document.id)
    assert failed.status == "failed" and failed.error == "document_too_long"


@pytest.mark.parametrize("published", [False, True])
def test_a_document_whose_worker_keeps_dying_does_not_stay_in_progress(
    settings, database, published
):
    p = _persistence(settings, database, job_max_attempts=2)
    session, _ = p.sessions.create()
    document, job_id = _upload(p, session.id, GUARDRAIL_DOC)
    for _ in range(2):
        assert p.jobs.claim("dying-worker", 60) is not None
        p.documents.start_processing(document.id)
        if published:  # it died between the last chunk and the end of the job
            vectors = FakeEmbedder().embed([GUARDRAIL_DOC])
            p.documents.store_chunks(document.id, ["text"], vectors, embedding_model="m")
        _expire_leases(database)
    p.worker.run_until_idle()
    assert p.jobs.get(job_id).status == "failed"
    after = p.documents.get(session.id, document.id)
    assert (after.status, after.error) == (
        ("ready", None) if published else ("failed", "lease_expired")
    )


def test_a_job_that_outlasts_its_lease_is_not_started_twice(database):
    queue = JobQueue(database, backoff_base_s=0)
    running, finish = threading.Event(), threading.Event()

    def slow(job):
        running.set()
        assert finish.wait(30)
        return {}

    worker = JobWorker(queue, {"test": JobHandler(run=slow)}, lease_s=1.5)
    job_id = queue.enqueue("test", {})
    with ThreadPoolExecutor(1) as pool:
        run = pool.submit(worker.run_once)
        try:
            assert running.wait(10)
            time.sleep(2)
            assert queue.claim("another-worker", 60) is None
        finally:
            finish.set()
        assert run.result(10) is True
    job = queue.get(job_id)
    assert job.status == "succeeded" and job.attempts == 1
    assert queue.renew(job, worker.worker_id, 60) is False  # nothing is left to renew


# --- clean-up ------------------------------------------------------------------------------------
def test_expired_sessions_are_purged_when_the_database_is_used_anyway(settings, database):
    p = _persistence(settings, database, job_worker_enabled=True)
    now = [0.0]
    p.worker._clock = lambda: now[0]
    p.start()
    try:
        _wait_until(lambda: p.worker._last_maintenance is not None)
        _, token = p.sessions.create()
        with database.connection() as conn:
            conn.execute("UPDATE scrag.sessions SET expires_at = now() - interval '1 second'")
        now[0] += settings.session_cleanup_interval_s
        assert p.sessions.authenticate(token) is None  # a read, as any request makes
        _wait_until(lambda: p.worker._last_maintenance == now[0])
        _wait_until(lambda: _count(database, "sessions") == 0)
    finally:
        p.worker.stop()
