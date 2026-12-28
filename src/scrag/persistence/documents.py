"""Uploaded documents, their chunks, and session-scoped search over them.

Isolation: every read and write filters on ``session_id`` (chunks carry it
denormalized, so a search can never join into another session's rows), and a
document from another session is reported as not found.
"""

from __future__ import annotations

import math
import re
import unicodedata
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..errors import NotFoundError, SessionQuotaExceededError, StorageFullError
from ..sparse import split_words
from .database import Database, retry_conflicts
from .jobs import JobQueue
from .records import DocumentContent, DocumentRecord

INGEST_JOB = "ingest_document"
_DOC_COLUMNS = (
    "id, filename, content_hash, size_bytes, status, error, chunk_count, created_at, updated_at"
)
_MAX_QUERY_TERMS = 32
_MAX_IDENTIFIERS = 8
# What each identifier of the question adds to the rank of a chunk that contains it.
# ts_rank_cd gives 0.1 per matching word, so this outweighs a few common words.
_IDENTIFIER_RANK = 1.0


def vector_literal(vector: Sequence[float] | np.ndarray) -> str:
    """pgvector's text form, e.g. ``[0.1,0.2]`` (avoids a client-side type adapter)."""
    return "[" + ",".join(format(float(x), ".8g") for x in vector) + "]"


def keyword_query(text: str) -> str | None:
    """An OR-of-terms ``to_tsquery`` string, or None if the text has no usable terms.

    Terms come from the same word splitter as the in-process BM25 index, reduced to
    letters, digits and their marks so no tsquery operator can be injected. OR
    semantics (not ``websearch_to_tsquery``'s AND) because questions rarely contain
    every term of the passage that answers them.

    Postgres compares words exactly as they were stored. A letter and its accent can be
    one character or two there, so after the words as typed come both other spellings.
    It also keeps text without spaces between words (Chinese, Japanese, Thai) in one
    piece up to the next punctuation mark: such a term matches only the same piece.
    """
    words = _words(text)
    terms = list(dict.fromkeys(part for word in words for part in re.split(r"[._-]", word)))
    return " | ".join(terms[:_MAX_QUERY_TERMS]) or None


def identifier_patterns(text: str) -> list[str]:
    """Regular expressions for the file names, versions, dates and setting names in ``text``.

    Postgres stores ``config.py``, ``0.7.6`` and ``src/scrag/config.py`` as one word each. A
    ``tsquery`` with their parts doesn't match those, and one with ``config.py`` doesn't match
    the path, so the text of the chunks is searched for them instead. Plain words with a
    hyphen ("well-known") and abbreviations ("e.g.") are left to :func:`keyword_query`.

    A word consists of letters, digits, their marks and ``._-``: only the dot needs escaping.
    """
    patterns: dict[str, None] = {}
    for word in _words(text):
        parts = re.split(r"[._-]", word)
        if (
            len(parts) > 1
            and re.search(r"[._\d]", word)
            and any(len(part) > 1 or part.isdigit() for part in parts)
        ):
            bare = re.sub(r"^v(?=\d)", "", word)  # "v0.7.6" and "0.7.6" are the same version
            patterns[r"\mv?" + bare.replace(".", r"\.") + r"\M"] = None
    return list(patterns)[:_MAX_IDENTIFIERS]


def _words(text: str) -> list[str]:
    """The words of ``text`` as typed, then in both spellings of letters with an accent."""
    spellings = [text, unicodedata.normalize("NFC", text), unicodedata.normalize("NFD", text)]
    return [word for spelling in spellings for word in split_words(spelling)]


@dataclass(frozen=True)
class ChunkHit:
    chunk_id: int
    document_id: uuid.UUID
    filename: str
    position: int
    text: str
    score: float


class DocumentStore:
    def __init__(
        self,
        db: Database,
        jobs: JobQueue,
        *,
        max_per_session: int = 5,
        max_total: int = 300,
    ) -> None:
        self.db = db
        self.jobs = jobs
        self.max_per_session = max_per_session
        self.max_total = max_total

    # --- visitor-facing -------------------------------------------------------------
    @retry_conflicts
    def create(
        self,
        session_id: uuid.UUID,
        *,
        filename: str,
        content: str,
        content_hash: str,
        size_bytes: int,
    ) -> tuple[DocumentRecord, uuid.UUID | None]:
        """Store an upload and enqueue its ingestion in one transaction.

        Returns ``(document, job_id)``. Uploading the same content twice in a
        session returns the existing document and ``job_id=None``, unless its
        ingestion had failed: then the upload takes its place, under a new id, so
        that a deletion of the failed one that arrives late can't hit it. Raises
        :class:`NotFoundError` if the session was deleted in the meantime.
        """
        with self.db.connection() as conn:
            # Serialize uploads per session so the quota check can't be raced.
            session = conn.execute(
                "SELECT 1 FROM scrag.sessions WHERE id = %s FOR UPDATE", (session_id,)
            ).fetchone()
            if session is None:  # deleted while the file was being read
                raise NotFoundError("the session no longer exists")
            conn.execute(
                "DELETE FROM scrag.documents"
                " WHERE session_id = %s AND content_hash = %s AND status = 'failed'",
                (session_id, content_hash),
            )
            existing = conn.execute(
                f"SELECT {_DOC_COLUMNS} FROM scrag.documents"
                " WHERE session_id = %s AND content_hash = %s",
                (session_id, content_hash),
            ).fetchone()
            if existing is not None:
                return DocumentRecord(**existing), None
            self._check_quotas(conn, session_id)
            row = conn.execute(
                "INSERT INTO scrag.documents"
                " (id, session_id, filename, content_hash, size_bytes, content)"
                " VALUES (%s, %s, %s, %s, %s, %s)"
                f" RETURNING {_DOC_COLUMNS}",
                (uuid.uuid4(), session_id, filename, content_hash, size_bytes, content),
            ).fetchone()
            document = DocumentRecord(**row)
            job_id = self.jobs.enqueue(
                INGEST_JOB,
                {"document_id": str(document.id)},
                session_id=session_id,
                conn=conn,
            )
        self.jobs.notify()  # after commit: the worker can now see the job
        return document, job_id

    def _check_quotas(self, conn: Any, session_id: uuid.UUID) -> None:
        counts = conn.execute(
            "SELECT (SELECT count(*) FROM scrag.documents WHERE session_id = %s) AS mine,"
            " (SELECT count(*) FROM scrag.documents) AS total",
            (session_id,),
        ).fetchone()
        if counts["mine"] >= self.max_per_session:
            raise SessionQuotaExceededError(f"session has {counts['mine']} documents")
        if counts["total"] >= self.max_total:
            raise StorageFullError(f"{counts['total']} documents stored in total")

    def for_session(self, session_id: uuid.UUID) -> list[DocumentRecord]:
        with self.db.connection() as conn:
            rows = conn.execute(
                f"SELECT {_DOC_COLUMNS} FROM scrag.documents WHERE session_id = %s"
                " ORDER BY created_at",
                (session_id,),
            ).fetchall()
        return [DocumentRecord(**row) for row in rows]

    def get(self, session_id: uuid.UUID, document_id: uuid.UUID) -> DocumentRecord:
        with self.db.connection() as conn:
            row = conn.execute(
                f"SELECT {_DOC_COLUMNS} FROM scrag.documents WHERE id = %s AND session_id = %s",
                (document_id, session_id),
            ).fetchone()
        if row is None:
            raise NotFoundError("document not found in this session")
        return DocumentRecord(**row)

    def content(self, session_id: uuid.UUID, document_id: uuid.UUID) -> DocumentContent:
        """The document's whole text, which its chunks are contiguous pieces of."""
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT id, filename, content FROM scrag.documents"
                " WHERE id = %s AND session_id = %s",
                (document_id, session_id),
            ).fetchone()
        if row is None:
            raise NotFoundError("document not found in this session")
        return DocumentContent(**row)

    @retry_conflicts
    def delete(self, session_id: uuid.UUID, document_id: uuid.UUID) -> None:
        with self.db.connection() as conn:
            cur = conn.execute(
                "DELETE FROM scrag.documents WHERE id = %s AND session_id = %s",
                (document_id, session_id),
            )
            if not cur.rowcount:
                raise NotFoundError("document not found in this session")

    # --- worker-facing -----------------------------------------------------------------
    def start_processing(self, document_id: uuid.UUID) -> tuple[uuid.UUID, str] | None:
        """Mark a document as processing; returns ``(session_id, text)``.

        None if there is nothing left to do: the document was deleted, or an earlier run of
        the job stored its chunks and died before it could say so.
        """
        with self.db.connection() as conn:
            row = conn.execute(
                "UPDATE scrag.documents SET status = 'processing', error = NULL,"
                " updated_at = now() WHERE id = %s AND status <> 'ready'"
                " RETURNING session_id, content",
                (document_id,),
            ).fetchone()
        return (row["session_id"], row["content"]) if row else None

    @retry_conflicts
    def store_chunks(
        self,
        document_id: uuid.UUID,
        texts: list[str],
        vectors: np.ndarray,
        *,
        embedding_model: str,
    ) -> int | None:
        """Replace a document's chunks and mark it ready (idempotent: safe to retry).

        Returns the chunk count, or None if the document was deleted meanwhile.
        """
        if len(texts) != len(vectors):
            raise ValueError("texts and vectors must have the same length")
        with self.db.connection() as conn:
            # The session's row first, like every other writer. The chunks refer to it, so
            # their INSERT locks it anyway: after the document, that could deadlock with the
            # deletion of the session.
            session = conn.execute(
                "SELECT s.id FROM scrag.sessions s JOIN scrag.documents d ON d.session_id = s.id"
                " WHERE d.id = %s FOR KEY SHARE OF s",
                (document_id,),
            ).fetchone()
            doc = conn.execute(
                "SELECT session_id FROM scrag.documents WHERE id = %s FOR UPDATE", (document_id,)
            ).fetchone()
            if session is None or doc is None:
                return None
            conn.execute("DELETE FROM scrag.chunks WHERE document_id = %s", (document_id,))
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO scrag.chunks"
                    " (document_id, session_id, position, text, embedding, embedding_model)"
                    " VALUES (%s, %s, %s, %s, %s::vector, %s)",
                    [
                        (
                            document_id,
                            doc["session_id"],
                            position,
                            text,
                            vector_literal(vectors[position]),
                            embedding_model,
                        )
                        for position, text in enumerate(texts)
                    ],
                )
            conn.execute(
                "UPDATE scrag.documents SET status = 'ready', error = NULL, chunk_count = %s,"
                " updated_at = now() WHERE id = %s",
                (len(texts), document_id),
            )
        return len(texts)

    def mark_failed(self, document_id: uuid.UUID, code: str, *, conn: Any = None) -> None:
        """Mark a document as failed, unless its chunks are already published. Pass ``conn``
        to do it inside the caller's transaction."""
        if conn is None:
            with self.db.connection() as own:
                self.mark_failed(document_id, code, conn=own)
            return
        conn.execute(
            "UPDATE scrag.documents SET status = 'failed', error = %s, updated_at = now()"
            " WHERE id = %s AND status <> 'ready'",
            (code[:64], document_id),
        )

    # --- search ------------------------------------------------------------------------
    def search_dense(
        self,
        session_id: uuid.UUID,
        query_vector: Sequence[float] | np.ndarray,
        k: int,
        *,
        embedding_model: str,
    ) -> list[ChunkHit]:
        """Cosine-nearest chunks among the session's ready documents (exact scan)."""
        literal = vector_literal(query_vector)
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT c.id AS chunk_id, c.document_id, d.filename, c.position, c.text,"
                " 1 - (c.embedding <=> %(q)s::vector) AS score"
                " FROM scrag.chunks c JOIN scrag.documents d ON d.id = c.document_id"
                " WHERE c.session_id = %(s)s AND d.session_id = %(s)s"
                "   AND c.embedding_model = %(m)s AND d.status = 'ready'"
                " ORDER BY c.embedding <=> %(q)s::vector, c.id LIMIT %(k)s",
                {"q": literal, "s": session_id, "m": embedding_model, "k": k},
            ).fetchall()
        # Cosine distance involving a zero vector is NaN in pgvector; never let
        # a NaN reach ranking or a JSON response.
        return [
            ChunkHit(**{**row, "score": row["score"] if math.isfinite(row["score"]) else 0.0})
            for row in rows
        ]

    def search_keyword(self, session_id: uuid.UUID, query: str, k: int) -> list[ChunkHit]:
        """Full-text matches (OR of query terms) ranked by ``ts_rank_cd``, plus
        :data:`_IDENTIFIER_RANK` for each identifier of the query that a chunk contains."""
        terms = keyword_query(query)
        if terms is None:
            return []
        patterns = identifier_patterns(query)
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT c.id AS chunk_id, c.document_id, d.filename, c.position, c.text,"
                " ts_rank_cd(c.tsv, q.query) + %(r)s * (SELECT count(*)"
                "   FROM unnest(%(i)s::text[]) AS i(pattern) WHERE c.text ~* i.pattern) AS score"
                " FROM scrag.chunks c JOIN scrag.documents d ON d.id = c.document_id,"
                " to_tsquery('english', %(t)s) AS q(query)"
                " WHERE c.session_id = %(s)s AND d.session_id = %(s)s"
                "   AND d.status = 'ready'"
                "   AND (c.tsv @@ q.query OR c.text ~* ANY(%(i)s::text[]))"
                " ORDER BY score DESC, c.id LIMIT %(k)s",
                {
                    "t": terms,
                    "i": patterns,
                    "r": _IDENTIFIER_RANK,
                    "s": session_id,
                    "k": k,
                },
            ).fetchall()
        return [ChunkHit(**row) for row in rows]
