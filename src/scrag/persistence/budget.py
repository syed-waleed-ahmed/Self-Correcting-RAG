"""The demo's daily quotas, stored in Postgres so that they survive restarts.

The in-process :class:`~scrag.demo.DailyBudget` and :class:`~scrag.demo.ClientQuota`
reset whenever the free-tier instance restarts, and it restarts after every 15-minute
sleep: "30 per day" would really mean "30 per wake-up", and a client could get a fresh
share by waiting. These versions count in ``scrag.usage_counters``: one row per subject
and UTC day, updated atomically with a conditional upsert. The daily limits on new
sessions and uploads count each client in the same way.

If the database is unavailable, both fall back to the in-process quota, so the core
demo keeps working (a quota guard, not billing: counts may be slightly off across a
database outage).
"""

from __future__ import annotations

import hashlib
import hmac
from collections.abc import Callable
from datetime import date, datetime, timedelta
from typing import Any

from ..demo import ClientQuota, DailyBudget, next_reset, seconds_until_reset, utc_now
from ..errors import (
    ClientQuotaExceededError,
    DatabaseUnavailableError,
    DemoBudgetExhaustedError,
)
from ..logging_config import get_logger
from .database import Database

logger = get_logger(__name__)

_CLIENT_PREFIX = "client:"


def _take(db: Database, subject: str, day: date, units: int, limit: int) -> bool:
    """Count ``units`` for ``subject`` unless that would exceed ``limit``."""
    if units > limit:  # the first row of a day is inserted without a comparison
        return False
    with db.connection() as conn:
        row = conn.execute(
            "INSERT INTO scrag.usage_counters AS u (subject, window_start, used)"
            " VALUES (%(s)s, %(d)s, %(n)s)"
            " ON CONFLICT (subject, window_start) DO UPDATE SET used = u.used + %(n)s"
            " WHERE u.used + %(n)s <= %(limit)s"
            " RETURNING used",
            {"s": subject, "d": day, "n": units, "limit": limit},
        ).fetchone()
    return row is not None


def _give_back(db: Database, subject: str, day: date, units: int) -> None:
    with db.connection() as conn:
        conn.execute(
            "UPDATE scrag.usage_counters SET used = GREATEST(0, used - %s)"
            " WHERE subject = %s AND window_start = %s",
            (units, subject, day),
        )


def _used(db: Database, subject: str, day: date) -> int:
    with db.connection() as conn:
        row = conn.execute(
            "SELECT used FROM scrag.usage_counters WHERE subject = %s AND window_start = %s",
            (subject, day),
        ).fetchone()
    return int(row["used"]) if row else 0


class PersistentDailyBudget:
    """The budget of live runs that all clients share."""

    def __init__(
        self,
        db: Database,
        limit: int,
        *,
        subject: str = "demo:live_runs",
        now: Callable[[], datetime] = utc_now,
    ) -> None:
        self.db = db
        self.limit = limit
        self.subject = subject
        self._now = now
        self.fallback = DailyBudget(limit, now=now)

    def consume(self, units: int = 1) -> date:
        now = self._now()
        try:
            taken = _take(self.db, self.subject, now.date(), units, self.limit)
        except DatabaseUnavailableError:
            logger.warning("Budget database unavailable; using the in-process budget")
            return self.fallback.consume(units)
        if not taken:
            raise DemoBudgetExhaustedError(retry_after=seconds_until_reset(now))
        return now.date()

    def refund(self, units: int = 1, *, day: date | None = None) -> None:
        try:
            _give_back(self.db, self.subject, day or self._now().date(), units)
        except DatabaseUnavailableError:
            self.fallback.refund(units, day=day)

    def status(self) -> dict[str, Any]:
        now = self._now()
        try:
            used = _used(self.db, self.subject, now.date())
        except DatabaseUnavailableError:
            return self.fallback.status()
        return {
            "limit": self.limit,
            "remaining": max(0, self.limit - used),
            "resets_at": next_reset(now).isoformat(),
        }


class PersistentClientQuota:
    """Each client's daily share of live runs, or with a ``purpose`` its share of
    something else; ``error`` is raised when it is used up.

    Counters are stored under ``client:`` plus a keyed hash (HMAC-SHA256 with a
    server secret) of the client key: the address itself is never stored, and
    :func:`purge_client_counters` deletes the rows after a day.
    """

    def __init__(
        self,
        db: Database,
        limit: int,
        *,
        secret: bytes,
        purpose: str = "",
        error: type[ClientQuotaExceededError] = ClientQuotaExceededError,
        now: Callable[[], datetime] = utc_now,
    ) -> None:
        self.db = db
        self.limit = limit
        self._secret = secret
        self._prefix = _CLIENT_PREFIX + (f"{purpose}:" if purpose else "")
        self._error = error
        self._now = now
        self.fallback = ClientQuota(limit, error=error, now=now)

    def subject(self, key: str) -> str:
        digest = hmac.new(self._secret, key.encode("utf-8"), hashlib.sha256).hexdigest()
        return self._prefix + digest[:32]

    def consume(self, key: str, units: int = 1) -> date:
        now = self._now()
        try:
            taken = _take(self.db, self.subject(key), now.date(), units, self.limit)
        except DatabaseUnavailableError:
            logger.warning("Client quota database unavailable; using the in-process quota")
            return self.fallback.consume(key, units)
        if not taken:
            raise self._error(retry_after=seconds_until_reset(now))
        return now.date()

    def refund(self, key: str, units: int = 1, *, day: date | None = None) -> None:
        try:
            _give_back(self.db, self.subject(key), day or self._now().date(), units)
        except DatabaseUnavailableError:
            self.fallback.refund(key, units, day=day)

    def remaining(self, key: str) -> int:
        try:
            used = _used(self.db, self.subject(key), self._now().date())
        except DatabaseUnavailableError:
            return self.fallback.remaining(key)
        return max(0, self.limit - used)


def purge_client_counters(db: Database, *, today: date | None = None) -> int:
    """Delete per-client counters from before yesterday (they only matter for today).

    Returns how many were removed.
    """
    today = today or utc_now().date()
    with db.connection() as conn:
        cur = conn.execute(
            "DELETE FROM scrag.usage_counters WHERE subject LIKE %s AND window_start < %s",
            (_CLIENT_PREFIX + "%", today - timedelta(days=1)),
        )
        return int(cur.rowcount or 0)
