"""Conversation history, scoped to a session.

Every query filters on ``session_id``; a conversation from another session is
indistinguishable from one that does not exist (404, never 403).
"""

from __future__ import annotations

import uuid
from typing import Any

from ..errors import NotFoundError
from ..loaders import storable_text
from .database import Database
from .records import ConversationDetail, ConversationRecord, MessageRecord

_TITLE_CHARS = 80


def make_title(question: str) -> str:
    title = " ".join(question.split())
    return title if len(title) <= _TITLE_CHARS else title[: _TITLE_CHARS - 1].rstrip() + "…"


def _storable(value: Any) -> Any:
    """:func:`storable_text` for every text in a JSON value."""
    if isinstance(value, str):
        return storable_text(value)
    if isinstance(value, dict):
        return {_storable(key): _storable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_storable(item) for item in value]
    return value


class ConversationStore:
    def __init__(self, db: Database, *, max_messages_per_session: int = 400) -> None:
        self.db = db
        self.max_messages = max_messages_per_session

    def recent_turns(
        self, session_id: uuid.UUID, conversation_id: uuid.UUID, *, limit: int
    ) -> list[tuple[str, str]]:
        """The last ``limit`` questions with their answers, oldest first. Raises
        :class:`NotFoundError` unless the conversation belongs to the session."""
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT 1 FROM scrag.conversations WHERE id = %s AND session_id = %s",
                (conversation_id, session_id),
            ).fetchone()
            if row is None:
                raise NotFoundError("conversation not found in this session")
            rows = conn.execute(
                "SELECT role, content FROM scrag.messages"
                " WHERE conversation_id = %s AND session_id = %s ORDER BY id DESC LIMIT %s",
                (conversation_id, session_id, 2 * limit),
            ).fetchall()
        # append_turn writes a question and its answer together, in this order.
        texts = [row["content"] for row in reversed(rows)]
        return list(zip(texts[::2], texts[1::2], strict=False))

    def for_session(self, session_id: uuid.UUID, *, limit: int = 50) -> list[ConversationRecord]:
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT c.id, c.title, c.created_at, c.updated_at,"
                " (SELECT count(*) FROM scrag.messages m WHERE m.conversation_id = c.id)"
                "   AS message_count"
                " FROM scrag.conversations c WHERE c.session_id = %s"
                " ORDER BY c.updated_at DESC LIMIT %s",
                (session_id, limit),
            ).fetchall()
        return [ConversationRecord(**row) for row in rows]

    def get(
        self, session_id: uuid.UUID, conversation_id: uuid.UUID, *, message_limit: int = 200
    ) -> ConversationDetail:
        with self.db.connection() as conn:
            head = conn.execute(
                "SELECT c.id, c.title, c.created_at, c.updated_at,"
                " (SELECT count(*) FROM scrag.messages m WHERE m.conversation_id = c.id)"
                "   AS message_count"
                " FROM scrag.conversations c WHERE c.id = %s AND c.session_id = %s",
                (conversation_id, session_id),
            ).fetchone()
            if head is None:
                raise NotFoundError("conversation not found in this session")
            rows = conn.execute(  # the newest ones, oldest first
                "SELECT * FROM (SELECT id, role, content, metadata, created_at"
                " FROM scrag.messages WHERE conversation_id = %s AND session_id = %s"
                " ORDER BY id DESC LIMIT %s) AS newest ORDER BY id",
                (conversation_id, session_id, message_limit),
            ).fetchall()
        return ConversationDetail(**head, messages=[MessageRecord(**row) for row in rows])

    def rename(
        self, session_id: uuid.UUID, conversation_id: uuid.UUID, title: str
    ) -> ConversationRecord:
        """Set the title. The conversation keeps its place in the list."""
        with self.db.connection() as conn:
            row = conn.execute(
                "UPDATE scrag.conversations c SET title = %s WHERE c.id = %s AND c.session_id = %s"
                " RETURNING c.id, c.title, c.created_at, c.updated_at,"
                " (SELECT count(*) FROM scrag.messages m WHERE m.conversation_id = c.id)"
                "   AS message_count",
                (" ".join(storable_text(title).split()), conversation_id, session_id),
            ).fetchone()
        if row is None:
            raise NotFoundError("conversation not found in this session")
        return ConversationRecord(**row)

    def delete(self, session_id: uuid.UUID, conversation_id: uuid.UUID) -> None:
        with self.db.connection() as conn:
            cur = conn.execute(
                "DELETE FROM scrag.conversations WHERE id = %s AND session_id = %s",
                (conversation_id, session_id),
            )
            if not cur.rowcount:
                raise NotFoundError("conversation not found in this session")

    def append_turn(
        self,
        session_id: uuid.UUID,
        conversation_id: uuid.UUID | None,
        question: str,
        answer: str,
        metadata: dict[str, Any],
    ) -> uuid.UUID | None:
        """Record a question and its answer. Creates the conversation when
        ``conversation_id`` is None. Returns the conversation id, or None when the
        session's message quota is used up (nothing is recorded then)."""
        from psycopg.types.json import Jsonb

        question, answer = storable_text(question), storable_text(answer)
        metadata = _storable(metadata)
        with self.db.connection() as conn:
            # Serialize turns per session so the quota check can't be raced.
            session = conn.execute(
                "SELECT 1 FROM scrag.sessions WHERE id = %s FOR UPDATE", (session_id,)
            ).fetchone()
            if session is None:  # deleted while the question was being answered
                raise NotFoundError("the session no longer exists")
            used = conn.execute(
                "SELECT count(*) AS n FROM scrag.messages WHERE session_id = %s", (session_id,)
            ).fetchone()["n"]
            if used + 2 > self.max_messages:
                return None
            if conversation_id is None:
                conversation_id = uuid.uuid4()
                conn.execute(
                    "INSERT INTO scrag.conversations (id, session_id, title) VALUES (%s, %s, %s)",
                    (conversation_id, session_id, make_title(question)),
                )
            else:
                cur = conn.execute(
                    "UPDATE scrag.conversations SET updated_at = now()"
                    " WHERE id = %s AND session_id = %s",
                    (conversation_id, session_id),
                )
                if not cur.rowcount:
                    raise NotFoundError("conversation not found in this session")
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO scrag.messages"
                    " (conversation_id, session_id, role, content, metadata)"
                    " VALUES (%s, %s, %s, %s, %s)",
                    [
                        (conversation_id, session_id, "user", question, Jsonb({})),
                        (conversation_id, session_id, "assistant", answer, Jsonb(metadata)),
                    ],
                )
        return conversation_id
