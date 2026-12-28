"""Progress events and the Server-Sent Events endpoints."""

from __future__ import annotations

import asyncio
import json
import threading
import time

import pytest

from scrag.api import streaming
from scrag.errors import LLMError
from scrag.run_control import current_run

from .conftest import FakeChatClient, make_client, make_container, verdict

PASS = verdict(1.0)


def parse_sse(text: str) -> list[tuple[str, dict]]:
    """Parse an SSE body into (event, data) pairs, skipping comments."""
    events = []
    for block in text.split("\n\n"):
        kind, data = "message", []
        for line in block.splitlines():
            if line.startswith(":"):
                continue
            if line.startswith("event:"):
                kind = line[6:].strip()
            elif line.startswith("data:"):
                data.append(line[5:].lstrip())
        if data:
            events.append((kind, json.loads("\n".join(data))))
    return events


def _app(settings, sample_chunks, chat, **overrides):
    container = make_container(settings, sample_chunks, chat, **overrides)
    return make_client(container), container


# --- pipeline events ----------------------------------------------------------------
def test_pipeline_reports_each_stage(settings, sample_chunks):
    chat = FakeChatClient(generator=["first try", "better"], evaluator=[verdict(0.2), PASS])
    _, container = _app(settings, sample_chunks, chat)
    events: list[dict] = []
    result = container.pipeline.run("what does a guardrail filter", on_event=events.append)

    stages = [(e["stage"], e["status"], e.get("attempt")) for e in events]
    assert stages == [
        ("retrieve", "done", None),
        ("guardrail", "done", None),
        ("generate", "started", 1),
        ("generate", "done", 1),
        ("evaluate", "ok", 1),
        ("generate", "started", 2),
        ("generate", "done", 2),
        ("evaluate", "ok", 2),
    ]
    assert events[0]["count"] == 3 and events[1]["of"] == 3
    assert [e["passed"] for e in events if e["stage"] == "evaluate"] == [False, True]
    assert result.answer == "better" and result.attempts == 2


def test_a_failing_listener_never_breaks_the_pipeline(settings, sample_chunks):
    _, container = _app(settings, sample_chunks, FakeChatClient())

    def broken(event):
        raise RuntimeError("UI went away")

    result = container.pipeline.run("what is rag", on_event=broken)
    assert result.evaluation_status == "passed"


# --- /query/stream --------------------------------------------------------------------
def test_query_stream_sends_progress_then_the_query_result(settings, sample_chunks):
    client, _ = _app(settings, sample_chunks, FakeChatClient(generator="Streamed answer."))
    with client:
        response = client.post(
            "/api/v1/query/stream", json={"query": "what is rag", "use_cache": False}
        )
        plain = client.post("/api/v1/query", json={"query": "what is rag", "use_cache": False})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache, no-transform"
    events = parse_sse(response.text)
    kinds = [kind for kind, _ in events]
    assert kinds[-1] == "result" and set(kinds[:-1]) == {"progress"}
    assert [e["stage"] for k, e in events if k == "progress"][:2] == ["retrieve", "guardrail"]
    result = events[-1][1]
    assert result["answer"] == "Streamed answer."
    assert set(result) == set(plain.json())  # the same body as /query


def test_query_stream_reports_a_cache_hit(settings, sample_chunks):
    client, _ = _app(settings, sample_chunks, FakeChatClient(generator="Fresh."))
    with client:
        client.post("/api/v1/query", json={"query": "what is rag"})  # fills the cache
        events = parse_sse(client.post("/api/v1/query/stream", json={"query": "what is rag"}).text)
    assert events[0] == ("progress", {"stage": "cache", "status": "hit", "source": "recent"})
    assert events[-1][0] == "result" and events[-1][1]["cached"] is True


def test_query_stream_failure_is_an_error_event_and_refunds_the_budget(settings, sample_chunks):
    chat = FakeChatClient(generator=LLMError("provider down"))
    client, container = _app(settings, sample_chunks, chat, demo_mode=True)
    with client:
        response = client.post(
            "/api/v1/query/stream", json={"query": "what is rag", "use_cache": False}
        )
    kind, error = parse_sse(response.text)[-1]
    assert kind == "error"
    assert error["error"] == "llm_error" and error["status"] == 502
    assert "provider down" not in json.dumps(error)  # sanitized
    assert error["request_id"] == response.headers["x-request-id"]
    assert container.budget.status()["remaining"] == settings.demo_daily_query_budget


def test_query_stream_checks_fail_as_plain_http_errors(settings, sample_chunks):
    client, _ = _app(settings, sample_chunks, FakeChatClient(), demo_mode=True)
    with client:
        too_long = client.post("/api/v1/query/stream", json={"query": "x" * 400})
        session_scope = client.post(
            "/api/v1/query/stream", json={"query": "rag", "scope": "session"}
        )
    assert too_long.status_code == 400 and too_long.json()["error"] == "query_too_long"
    assert session_scope.status_code == 503  # no database configured
    assert session_scope.json()["error"] == "persistence_disabled"


# --- /agent/run/stream ----------------------------------------------------------------
def test_agent_stream_relays_the_trace_live(settings, sample_chunks):
    plan = json.dumps({"steps": [{"tool": "document_search", "input": {"query": "guardrail"}}]})
    chat = FakeChatClient(generator=[plan, "A guardrail filters context [1]."], evaluator=PASS)
    client, _ = _app(settings, sample_chunks, chat)
    with client:
        response = client.post("/api/v1/agent/run/stream", json={"task": "What is a guardrail?"})
    events = parse_sse(response.text)
    progress = [e for k, e in events if k == "progress"]
    assert [e["stage"] for e in progress] == ["plan", "tool", "synthesize", "verify"]
    kind, result = events[-1]
    assert kind == "result" and result["status"] == "completed"
    assert [t["seq"] for t in result["trace"]] == [e["seq"] for e in progress]


def test_demo_info_advertises_features(settings, sample_chunks):
    client, _ = _app(settings, sample_chunks, FakeChatClient())
    with client:
        features = client.get("/api/v1/demo").json()["features"]
    assert features == {"sessions": False, "agent": True, "streaming": True}


# --- stop ---------------------------------------------------------------------------------
async def _read_until_disconnect(response, after: int, when=lambda: True) -> list[str]:
    """Serve ``response`` to a client that hangs up after ``after`` chunks, once ``when``
    returns."""
    received: list[str] = []
    gone = asyncio.Event()

    async def receive():
        await gone.wait()
        assert await asyncio.to_thread(when)
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.body" and message["body"]:
            received.append(message["body"].decode())
            if len(received) == after:
                gone.set()

    scope = {"type": "http", "asgi": {"spec_version": "2.3"}}
    await asyncio.wait_for(response(scope, receive, send), 10)
    return received


def test_closing_the_stream_stops_the_run_before_its_next_llm_call(settings, sample_chunks):
    in_first_call, hung_up = threading.Event(), threading.Event()

    class Client(FakeChatClient):
        def complete(self, **kwargs):
            current_run().check()  # as the real client does before every call
            text = super().complete(**kwargs)
            if len(self.calls) == 1:
                in_first_call.set()
                hung_up.wait(10)
            return text

    chat = Client()
    _, container = _app(settings, sample_chunks, chat)
    finished = threading.Event()

    def work(emit):
        try:
            return container.pipeline.run("what is rag", on_event=emit).model_dump(mode="json")
        finally:
            finished.set()

    async def visit():
        received = await _read_until_disconnect(
            streaming.sse_response(work), after=1, when=lambda: in_first_call.wait(10)
        )
        hung_up.set()
        return received

    received = asyncio.run(visit())
    assert finished.wait(10)
    assert len(chat.calls) == 1 and '"stage":"retrieve"' in received[0]


def test_a_quiet_stream_is_kept_open_and_uses_no_pool_thread(monkeypatch):
    monkeypatch.setattr(streaming, "_HEARTBEAT_S", 0.02)

    async def visit():
        def slow(emit):
            time.sleep(0.2)
            return {"ok": True}

        streams = [streaming.sse_response(slow) for _ in range(60)]  # the pool has 40
        start = time.perf_counter()
        bodies = await asyncio.gather(*(_read_until_disconnect(s, after=10**6) for s in streams))
        return bodies, time.perf_counter() - start

    bodies, took = asyncio.run(visit())
    assert {body[0] for body in bodies} == {": ping\n\n"}
    result = 'event: result\ndata: {"ok":true}\n\n'
    assert all(body.count(result) == 1 for body in bodies)
    assert took < 5


# --- agent --------------------------------------------------------------------------------
@pytest.mark.parametrize("path", ["/api/v1/agent/run", "/api/v1/agent/run/stream"])
def test_the_agent_works_on_what_a_follow_up_stands_for(settings, sample_chunks, path):
    plan = {"steps": [{"tool": "document_search", "input": {"query": "rag"}, "purpose": "p"}]}
    chat = FakeChatClient(
        rewriter="What does the guardrail filter?", generator=[json.dumps(plan), "Chunks [1]."]
    )
    client, _ = _app(settings, sample_chunks, chat)
    history = [{"question": "What is a guardrail?", "answer": "A filter."}]
    with client:
        response = client.post(path, json={"task": "What does it filter?", "history": history})
    assert response.status_code == 200, response.text
    if path.endswith("stream"):
        events = parse_sse(response.text)
        assert events[0][1]["stage"] == "rewrite"
        body = events[-1][1]
    else:
        body = response.json()
    assert body["task"] == "What does it filter?" and body["answer"] == "Chunks [1]."
    assert body["standalone_question"] == "What does the guardrail filter?"
    assert body["history_saved"] is None  # there is no session
    assert "What does the guardrail filter?" in chat.prompts_for("generator")[0]
