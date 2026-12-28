"""Server-Sent Events for long-running requests.

The pipeline and the agent are synchronous and take seconds, so a streaming
endpoint runs the work on a thread and relays its progress through a queue:

* ``event: progress``: one per stage (pipeline) or trace event (agent);
* ``event: result``: the final response body, exactly as the non-streaming
  endpoint would return it;
* ``event: error``: ``{"error", "detail", "request_id", "status"}``, the same
  sanitized contract as an HTTP error response (plus the status it would have).

Checks that can fail fast (validation, rate limit, session) run before the
stream starts, so they still come back as ordinary HTTP errors. A comment line
is sent every 15 s while the work is quiet, so proxies keep long runs open.
That is traffic inside an active request, not keep-alive.

When the client closes the connection, the run is cancelled: it stops before its
next LLM call. An open stream occupies no thread of the server's pool, so waiting
visitors can't keep other requests (such as ``/health``) from being answered.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import threading
from collections.abc import AsyncIterator, Callable
from contextlib import suppress
from typing import Any

from fastapi.responses import StreamingResponse

from ..errors import RunCancelledError, ScragError
from ..logging_config import get_logger
from ..run_control import RunControl, control_run
from .error_handling import error_body, internal_error_body, log_failure

logger = get_logger(__name__)

Emit = Callable[[dict[str, Any]], None]
_HEARTBEAT_S = 15.0


def format_event(kind: str, data: Any) -> str:
    return f"event: {kind}\ndata: {json.dumps(data, separators=(',', ':'), default=str)}\n\n"


def _run(work: Callable[[Emit], Any], control: RunControl, send: Callable[[str], None]) -> None:
    """Do the work, sending each progress event and then the result, or the error."""
    try:
        with control_run(control=control):
            result = work(lambda event: send(format_event("progress", event)))
        send(format_event("result", result))
    except RunCancelledError:
        logger.info("Run stopped: the client closed the stream")
    except ScragError as exc:
        log_failure(exc, "in stream")
        body = {**error_body(exc.code, exc.public_message), "status": exc.http_status}
        if exc.retry_after is not None:
            body["retry_after"] = exc.retry_after
        send(format_event("error", body))
    except Exception:
        logger.exception("Unhandled error in stream")
        send(format_event("error", {**internal_error_body(), "status": 500}))


def sse_response(work: Callable[[Emit], Any]) -> StreamingResponse:
    """Run ``work(emit)`` on a thread and stream its progress, then its result."""
    control = RunControl()
    # Copy the request context so logs from the work carry the request ID.
    context = contextvars.copy_context()

    async def stream() -> AsyncIterator[str]:
        loop = asyncio.get_running_loop()
        events: asyncio.Queue[str | None] = asyncio.Queue()  # None: finished

        def send(event: str | None) -> None:
            with suppress(RuntimeError):  # the server is shutting down
                loop.call_soon_threadsafe(events.put_nowait, event)

        def target() -> None:
            try:
                context.run(_run, work, control, send)
            finally:
                send(None)

        threading.Thread(target=target, name="scrag-sse", daemon=True).start()
        try:
            while True:
                try:
                    event = await asyncio.wait_for(events.get(), _HEARTBEAT_S)
                except asyncio.TimeoutError:
                    yield ": ping\n\n"
                    continue
                if event is None:
                    return
                yield event
        finally:
            control.cancel()  # does nothing to a finished run

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )
