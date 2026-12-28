"""Time limit and cancellation of one run.

A run makes several LLM calls, each with retries and fallback models, so a timeout per
call does not bound the run. The LLM client asks the :class:`RunControl` of the current
context before every call and gives the call no more than the time that is left.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from .errors import RunCancelledError, RunTimeoutError

_current: ContextVar[RunControl | None] = ContextVar("scrag_run_control", default=None)


class RunControl:
    """The limits of one run; ``parent`` is the run that this one is part of."""

    def __init__(self, timeout_s: float | None = None, *, parent: RunControl | None = None) -> None:
        self._parent = parent
        self._deadline = None if timeout_s is None else time.monotonic() + timeout_s
        self._cancelled = threading.Event()

    def cancel(self) -> None:
        """Stop the run before its next LLM call (from any thread)."""
        self._cancelled.set()

    @property
    def cancelled(self) -> bool:
        return self._cancelled.is_set() or (self._parent is not None and self._parent.cancelled)

    def remaining(self) -> float | None:
        """Seconds left, or None without a limit."""
        own = None if self._deadline is None else self._deadline - time.monotonic()
        outer = None if self._parent is None else self._parent.remaining()
        limits = [seconds for seconds in (own, outer) if seconds is not None]
        return min(limits) if limits else None

    def check(self) -> None:
        """Raise if the run was cancelled or is out of time."""
        if self.cancelled:
            raise RunCancelledError()
        remaining = self.remaining()
        if remaining is not None and remaining <= 0:
            raise RunTimeoutError("the run is out of time")


def current_run() -> RunControl | None:
    return _current.get()


@contextmanager
def control_run(
    timeout_s: float | None = None, *, control: RunControl | None = None
) -> Iterator[RunControl]:
    """Bind a :class:`RunControl` to this context, within the limits of any outer one.

    ``control`` binds an existing one instead, which another thread can then cancel."""
    control = control or RunControl(timeout_s, parent=_current.get())
    token = _current.set(control)
    try:
        yield control
    finally:
        _current.reset(token)
