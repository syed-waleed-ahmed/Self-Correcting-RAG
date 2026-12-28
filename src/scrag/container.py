"""Composition root: build and wire all components from Settings.

Centralizing construction here keeps the API and CLI thin and makes the whole
graph trivially swappable in tests (build a container with fakes and inject it).
The embedder is constructed eagerly but loads its model lazily, so building a
container never imports torch. The pipeline is only built when an LLM key is
configured; without one, retrieval/ingestion still work and ``/query`` reports
a clear 503.
"""

from __future__ import annotations

import hashlib
import secrets
import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .agents import EvaluatorAgent, GeneratorAgent, GuardrailAgent, RewriterAgent
from .auth import JWTVerifier, build_verifier
from .chunking import Chunker, TokenCounter
from .config import Settings
from .demo import (
    AnswerCache,
    Budget,
    ClientQuota,
    ClientShare,
    DailyBudget,
    RateLimiter,
    corpus_fingerprint,
)
from .embeddings import Embedder, create_embedder
from .errors import (
    ClientSessionQuotaExceededError,
    ClientUploadQuotaExceededError,
    IngestInProgressError,
)
from .ingest import IngestStats, ingest
from .llm.client import ChatClient, OpenAICompatibleClient
from .logging_config import get_logger
from .models import Chunk
from .orchestration import (
    AgentWorkflow,
    CorpusCatalog,
    ToolRegistry,
    WebFetcher,
    WorkflowLimits,
    calculator_tool,
    document_search_tool,
    reindex_tool,
    sql_query_tool,
    web_fetch_tool,
)
from .pipeline import SelfCorrectingRAGPipeline
from .reranker import FastEmbedReranker, Reranker, RerankingRetriever
from .retriever import HybridRetriever, Retriever, SupportsRetrieve
from .vectorstore import create_vector_store
from .vectorstore.base import VectorStore

if TYPE_CHECKING:
    from .persistence import Database, Persistence

logger = get_logger(__name__)


@dataclass
class Container:
    settings: Settings
    embedder: Embedder
    store: VectorStore
    chunker: Chunker
    retriever: SupportsRetrieve
    tools: ToolRegistry
    answers: AnswerCache
    pipeline: SelfCorrectingRAGPipeline | None  # None when no LLM key configured
    agent: AgentWorkflow | None = None  # None when no LLM key configured
    rewriter: RewriterAgent | None = None  # None when no LLM key configured
    reranker: Reranker | None = None  # None unless SCRAG_RERANK_MODEL is set
    rate_limiter: RateLimiter | None = None  # demo mode only
    # Demo mode only: each client's share of the budget (in Postgres when configured).
    client_quota: ClientShare | None = None
    budget: Budget | None = None  # demo mode only (persisted when a database is configured)
    # Demo mode with a database only: each client's daily limits on new sessions and uploads.
    session_quota: ClientShare | None = None
    upload_quota: ClientShare | None = None
    persistence: Persistence | None = None  # None when no database is configured
    jwt_verifier: JWTVerifier | None = None  # None unless JWT admin auth is configured
    # One ingestion at a time per process; concurrent requests get a 409.
    ingest_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _fingerprint: tuple[int, str] | None = field(default=None, repr=False)

    def corpus_fingerprint(self) -> str:
        """Fingerprint of the indexed corpus, cached per store revision."""
        revision, _, chunks = self.store.versioned_snapshot()
        cached = self._fingerprint
        if cached is not None and revision != -1 and cached[0] == revision:
            return cached[1]
        value = corpus_fingerprint(chunks)
        self._fingerprint = (revision, value)
        return value

    def reranked(self, retriever: SupportsRetrieve) -> SupportsRetrieve:
        """``retriever`` with the configured reranker on top, if there is one."""
        if self.reranker is None:
            return retriever
        return RerankingRetriever(retriever, self.reranker, self.settings.rerank_candidates)

    def load_index(self) -> bool:
        """Load a persisted index into the store if one exists."""
        try:
            return self.store.load()
        except Exception as exc:  # noqa: BLE001 - surface but don't crash startup
            logger.warning("Could not load persisted index: %s", exc)
            return False

    def warm_up(self) -> float | None:
        """Load the embedding model and build the keyword index with one search.

        Otherwise the first visitor after every start pays for both (measured
        on the free instance: about 4.5 s). Returns the seconds taken, or None
        when the index is empty or warming failed (logged, never raised).
        """
        if len(self.store) == 0:
            return None
        start = time.perf_counter()
        try:
            self.retriever.retrieve("warm up", 1)
        except Exception:  # noqa: BLE001 - the first request will simply load lazily
            logger.warning("Warm-up failed; the first request will load the model", exc_info=True)
            return None
        took = time.perf_counter() - start
        logger.info("Warm-up done in %.1fs: embedding model and keyword index ready", took)
        return took

    def refresh_index(self) -> bool:
        """Pick up an index persisted by another process (e.g. another API worker).

        On failure the currently loaded index keeps serving.
        """
        try:
            return self.store.refresh_if_stale()
        except Exception as exc:  # noqa: BLE001 - degrade to the loaded index
            logger.warning("Could not refresh index; serving the loaded one: %s", exc)
            return False

    def run_ingest(self, *, reset: bool = True) -> IngestStats:
        """Ingest the configured docs directory, rejecting concurrent runs."""
        if not self.ingest_lock.acquire(blocking=False):
            raise IngestInProgressError()
        try:
            if not reset:
                # Upsert against the newest persisted index, not a stale copy
                # (another worker may have ingested since this one loaded).
                self.refresh_index()
            return ingest(
                embedder=self.embedder,
                store=self.store,
                chunker=self.chunker,
                docs_dir=self.settings.docs_dir,
                batch_size=self.settings.embedding_batch_size,
                reset=reset,
                max_document_bytes=self.settings.max_document_bytes,
                max_pdf_pages=self.settings.max_pdf_pages,
            )
        finally:
            self.ingest_lock.release()


def _client_key_secret(settings: Settings) -> bytes:
    """Key for hashing client addresses before they are stored (never stored raw)."""
    if settings.client_key_secret:
        return settings.client_key_secret.encode("utf-8")
    if settings.api_auth_token:  # stable across restarts, and already secret
        return hashlib.sha256(b"scrag-client-key:" + settings.api_auth_token.encode()).digest()
    logger.warning("No SCRAG_CLIENT_KEY_SECRET: per-client shares reset on restart")
    return secrets.token_bytes(32)


def build_retriever(
    settings: Settings,
    embedder: Embedder,
    store: VectorStore,
    mode: str | None = None,
    reranker: Reranker | None = None,
) -> SupportsRetrieve:
    """Build the retriever for ``mode`` (defaults to ``settings.retrieval_mode``)."""
    retriever: Retriever
    if (mode or settings.retrieval_mode) == "hybrid":
        retriever = HybridRetriever(
            embedder,
            store,
            default_top_k=settings.top_k,
            candidate_pool=settings.hybrid_candidate_pool,
            rrf_k=settings.rrf_k,
        )
    else:
        retriever = Retriever(embedder, store, default_top_k=settings.top_k)
    reranker = reranker or build_reranker(settings)
    if reranker is None:
        return retriever
    return RerankingRetriever(retriever, reranker, settings.rerank_candidates)


def build_reranker(settings: Settings) -> Reranker | None:
    if not settings.rerank_model:
        return None
    return FastEmbedReranker(
        settings.rerank_model,
        cache_dir=str(settings.embedding_cache_dir) if settings.embedding_cache_dir else None,
        threads=settings.embedding_threads,
    )


def build_container(
    settings: Settings,
    *,
    embedder: Embedder | None = None,
    store: VectorStore | None = None,
    chat_client: ChatClient | None = None,
    database: Database | None = None,
) -> Container:
    """Construct a fully wired :class:`Container`.

    The optional overrides exist so tests (and alternative deployments) can inject
    fakes without monkeypatching. Building never connects to the database.
    """
    embedder = embedder or create_embedder(settings)
    store = store or create_vector_store(settings)
    chunker = Chunker(
        chunk_size=settings.chunk_size,
        overlap=settings.chunk_overlap,
        tokens=embedder if isinstance(embedder, TokenCounter) else None,
    )
    reranker = build_reranker(settings)
    retriever = build_retriever(settings, embedder, store, reranker=reranker)
    client = chat_client or _build_chat_client(settings)

    persistence: Persistence | None = None
    if database is not None or settings.has_persistence:
        from .persistence import build_persistence

        persistence = build_persistence(
            settings, embedder=embedder, chunker=chunker, database=database
        )

    container = Container(
        settings=settings,
        embedder=embedder,
        store=store,
        chunker=chunker,
        retriever=retriever,
        reranker=reranker,
        tools=_build_tools(settings, retriever, store),
        answers=_build_answer_cache(settings),
        pipeline=None if client is None else _build_pipeline(settings, retriever, client),
        persistence=persistence,
        jwt_verifier=build_verifier(settings),
    )
    if settings.demo_mode:
        container.rate_limiter = RateLimiter(
            settings.demo_rate_limit_per_minute, settings.demo_rate_limit_burst
        )
        _add_quotas(container, persistence)
    # Sensitive, state-changing tool: registered everywhere (so the approval
    # flow is visible) but disabled on the public demo.
    container.tools.register(
        reindex_tool(
            lambda reset: container.run_ingest(reset=reset), enabled=not settings.demo_mode
        )
    )
    if client is not None and container.pipeline is not None:
        container.agent = AgentWorkflow(
            client,
            settings.generator_model,
            container.tools,
            container.pipeline.evaluator,
            limits=WorkflowLimits(
                max_steps=settings.agent_max_steps,
                max_llm_calls=settings.agent_max_llm_calls,
                timeout_s=settings.agent_timeout_s,
            ),
            eval_threshold=settings.eval_threshold,
            max_tokens=settings.generator_max_tokens,
        )
        container.rewriter = RewriterAgent(
            client, settings.rewriter_model or settings.guardrail_model
        )
    return container


def _build_chat_client(settings: Settings) -> ChatClient | None:
    if not settings.has_llm:
        logger.warning("No LLM key configured — /query will be unavailable.")
        return None
    return OpenAICompatibleClient(
        api_key=settings.llm_api_key or "",
        base_url=settings.llm_base_url,
        timeout=settings.llm_timeout,
        max_retries=settings.llm_max_retries,
        fallback_models=settings.llm_fallback_models,
        reasoning_effort=settings.llm_reasoning_effort,
    )


def _build_pipeline(
    settings: Settings, retriever: SupportsRetrieve, client: ChatClient
) -> SelfCorrectingRAGPipeline:
    return SelfCorrectingRAGPipeline(
        retriever=retriever,
        guardrail=GuardrailAgent(
            client,
            settings.guardrail_model,
            threshold=settings.guardrail_threshold,
            max_workers=settings.guardrail_max_workers,
            max_tokens=settings.guardrail_max_tokens,
            mode=settings.guardrail_mode,
        ),
        generator=GeneratorAgent(
            client, settings.generator_model, max_tokens=settings.generator_max_tokens
        ),
        evaluator=EvaluatorAgent(
            client, settings.evaluator_model, max_tokens=settings.evaluator_max_tokens
        ),
        top_k=settings.top_k,
        eval_threshold=settings.eval_threshold,
        max_self_correct_steps=settings.max_self_correct_steps,
        max_corrective_searches=settings.max_corrective_searches,
        timeout_s=settings.query_timeout_s,
    )


def _build_tools(
    settings: Settings, retriever: SupportsRetrieve, store: VectorStore
) -> ToolRegistry:
    """The agent's read-only tools."""

    def catalog_snapshot() -> tuple[int, list[Chunk]]:
        revision, _, chunks = store.versioned_snapshot()
        return revision, chunks

    fetcher: WebFetcher | None = None
    if settings.http_tool_allowed_hosts:
        fetcher = WebFetcher(
            settings.http_tool_allowed_hosts,
            max_bytes=settings.http_tool_max_bytes,
            timeout_s=settings.http_tool_timeout_s,
        )
    tools = ToolRegistry()
    tools.register(document_search_tool(retriever.retrieve))
    tools.register(calculator_tool())
    tools.register(
        sql_query_tool(CorpusCatalog(catalog_snapshot), enabled=settings.sql_tool_enabled)
    )
    tools.register(web_fetch_tool(fetcher))
    return tools


def _build_answer_cache(settings: Settings) -> AnswerCache:
    """The answer cache with the recorded samples; it works without them, too."""
    answers = AnswerCache(
        ttl_seconds=settings.answer_cache_ttl_seconds, max_entries=settings.answer_cache_size
    )
    try:
        loaded = answers.load_samples(settings.samples_path)
        if loaded:
            logger.info("Loaded %d recorded sample answers", loaded)
    except (OSError, ValueError, KeyError) as exc:
        logger.warning("Could not load sample answers from %s: %s", settings.samples_path, exc)
    return answers


def _add_quotas(container: Container, persistence: Persistence | None) -> None:
    """The demo's daily budget, each client's share of it and, with a database, each
    client's daily limits on new sessions and uploads.

    With a database, every instance shares them and they are kept across restarts.
    """
    settings = container.settings
    budget, share = settings.demo_daily_query_budget, settings.demo_client_daily_runs
    if persistence is None:
        container.budget, container.client_quota = DailyBudget(budget), ClientQuota(share)
        return
    from .persistence import PersistentClientQuota, PersistentDailyBudget

    db, secret = persistence.db, _client_key_secret(settings)
    container.budget = PersistentDailyBudget(db, budget)
    container.client_quota = PersistentClientQuota(db, share, secret=secret)
    container.session_quota = PersistentClientQuota(
        db,
        settings.demo_client_daily_sessions,
        secret=secret,
        purpose="sessions",
        error=ClientSessionQuotaExceededError,
    )
    container.upload_quota = PersistentClientQuota(
        db,
        settings.demo_client_daily_uploads,
        secret=secret,
        purpose="uploads",
        error=ClientUploadQuotaExceededError,
    )
