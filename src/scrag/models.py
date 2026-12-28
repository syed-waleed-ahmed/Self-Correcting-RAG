"""Domain and API data models (pydantic).

These are the serializable contracts shared across the retrieval, agent,
pipeline and API layers. Keeping them in one place makes the data flow explicit
and gives us free validation + JSON schema for the REST API.
"""

from __future__ import annotations

import hashlib
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field

# Outcome of a single evaluator call. "error" means the evaluator could not be
# reached; "invalid" means its reply could not be used. Neither is a judgement
# about answer quality.
EvaluationStatus = Literal["ok", "error", "invalid"]

# Overall verdict for the answer a pipeline run returns. "passed" only means that
# an LLM found enough of the answer's claims in the documents: a heuristic signal,
# not verification. "abstained" means the run declined to answer, because the
# documents don't hold the answer. "skipped" means there was nothing to search.
ResultStatus = Literal["passed", "below_threshold", "abstained", "unavailable", "skipped"]

# Why a search was made: for the question itself, because the guardrail found the first
# results insufficient, or because the evaluator found the answer incomplete.
SearchReason = Literal["question", "insufficient", "incomplete"]


class Chunk(BaseModel):
    """A unit of retrievable text derived from a source document."""

    id: str
    source: str = Field(description="Origin of the chunk, e.g. a filename.")
    text: str
    position: int = Field(default=0, description="Index of the chunk within its source.")
    metadata: dict[str, str] = Field(default_factory=dict)

    @staticmethod
    def make_id(source: str, position: int, text: str) -> str:
        """Deterministic, collision-resistant id for a chunk."""
        digest = hashlib.sha1(f"{source}:{position}:{text}".encode()).hexdigest()
        return digest[:16]


class RetrievedChunk(BaseModel):
    """A chunk plus the scores assigned to it during retrieval/guardrailing."""

    chunk: Chunk
    score: float = Field(description="Cosine similarity between query and chunk.")
    fusion_score: float | None = Field(
        default=None, description="Reciprocal Rank Fusion score (hybrid retrieval only)."
    )
    keyword_score: float | None = Field(
        default=None, description="BM25 score, if the chunk matched any query keyword."
    )
    rerank_score: float | None = Field(
        default=None, description="Score of the reranking model, if one is configured."
    )
    guardrail_score: float | None = Field(
        default=None, description="Relevance score from the guardrail agent, if run."
    )

    @property
    def rank_key(self) -> float:
        """The value retrieval ranked by: the reranker's, else the fused score, else cosine."""
        for value in (self.rerank_score, self.fusion_score):
            if value is not None:
                return value
        return self.score


class Claim(BaseModel):
    """One factual claim of an answer, as the evaluator sees it."""

    text: str
    supported: bool = Field(description="Whether the documents state it.")
    documents: list[int] = Field(
        default_factory=list, description="Those documents, numbered as in the answer's citations."
    )


class Search(BaseModel):
    """One retrieval of a run: the first one, or a corrective one."""

    query: str
    reason: SearchReason
    found: int = Field(description="Chunks that no earlier search of the run had found.")
    kept: int = Field(description="How many of them the guardrail let through.")


class Attempt(BaseModel):
    """A single generate→evaluate attempt within the self-correction loop."""

    number: int
    answer: str
    score: float | None = Field(
        description="Share of the answer's claims that the documents support, or null when "
        "the evaluation failed or the answer declines."
    )
    explanation: str
    evaluation_status: EvaluationStatus = "ok"
    abstained: bool = Field(default=False, description="The answer declines to answer.")
    claims: list[Claim] = Field(default_factory=list)
    missing: str = Field(default="", description="What the question asks and the answer lacks.")
    citations: list[int] = Field(
        default_factory=list,
        description="Documents the answer cites as [n]: used_chunks[n - 1].",
    )
    judge_model: str | None = Field(default=None, description="The model that evaluated it.")
    truncated: bool = Field(default=False, description="Cut off at the length limit.")


class PipelineResult(BaseModel):
    """The final result returned by the pipeline for a query."""

    query: str
    answer: str
    evaluation_score: float | None = Field(
        description="Score of the selected attempt, or null if it could not be evaluated."
    )
    evaluation_explanation: str
    evaluation_status: ResultStatus  # required: never default to "passed"
    attempts: int = Field(description="Number of generate/evaluate attempts executed.")
    best_attempt: int = Field(
        default=0, description="Number of the attempt whose answer was returned (0 if none)."
    )
    attempt_history: list[Attempt] = Field(default_factory=list)
    used_chunks: list[RetrievedChunk] = Field(description="What the answer's [1], [2]... are.")
    rejected_chunks: list[RetrievedChunk] = Field(
        default_factory=list, description="Retrieved, but judged irrelevant by the guardrail."
    )
    searches: list[Search] = Field(default_factory=list)
    guardrail_failed: bool = Field(
        default=False, description="The guardrail was unavailable, so the chunks are unchecked."
    )
    usage: dict[str, Any] | None = Field(
        default=None, description="Provider-reported LLM usage of this run (calls, tokens)."
    )
    timings_ms: dict[str, float] = Field(
        default_factory=dict, description="Milliseconds per stage, plus the total."
    )


# --------------------------------------------------------------------------
# API request/response schemas
# --------------------------------------------------------------------------
# What a query searches: the bundled sample corpus, the caller's session uploads,
# or both (fused). "session" and "all" need an X-Session-Token.
Scope = Literal["samples", "session", "all"]


class Turn(BaseModel):
    """An earlier question of a conversation, with its answer."""

    question: str = Field(min_length=1, max_length=4000)
    answer: str = Field(max_length=16_000)


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000, description="The user's question.")
    top_k: int | None = Field(default=None, ge=1, le=100)
    use_cache: bool = Field(
        default=True,
        description="Allow a cached answer (labelled as such). False forces a live run.",
    )
    scope: Scope = Field(default="samples", description="Which documents to search.")
    conversation_id: UUID | None = Field(
        default=None,
        description="Continue this conversation (session only): a follow-up is understood from "
        "its last turns, and the new turn is added to it. Omit to start a new one.",
    )
    history: list[Turn] = Field(
        default_factory=list,
        max_length=3,
        description="The last turns, for clients that keep the conversation themselves. "
        "Ignored with a conversation_id.",
    )


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=100)
    scope: Scope = "samples"


class ChunkView(BaseModel):
    """Trimmed chunk representation for API responses."""

    source: str
    text: str
    score: float
    fusion_score: float | None = None
    keyword_score: float | None = None
    rerank_score: float | None = None
    guardrail_score: float | None = None


class UsageSummary(BaseModel):
    """What one run cost: provider-reported tokens, and an estimate if prices are set."""

    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    by_model: dict[str, dict[str, int]] = Field(default_factory=dict)
    estimated_cost_usd: float | None = Field(
        default=None,
        description="At configured list prices (SCRAG_LLM_PRICES); null when not configured. "
        "The public demo runs on a free tier.",
    )


class QueryResponse(BaseModel):
    query: str
    answer: str
    evaluation_score: float | None
    evaluation_explanation: str
    evaluation_status: ResultStatus
    attempts: int = Field(description="Number of generate/evaluate attempts executed.")
    best_attempt: int = Field(description="Number of the attempt whose answer was returned.")
    attempt_history: list[Attempt]
    used_chunks: list[ChunkView] = Field(description="What the answer's [1], [2]... refer to.")
    rejected_chunks: list[ChunkView] = Field(
        default_factory=list, description="Retrieved, but judged irrelevant by the guardrail."
    )
    searches: list[Search] = Field(
        default_factory=list, description="The searches of the run; more than one if corrected."
    )
    guardrail_failed: bool = False
    standalone_question: str | None = Field(
        default=None, description="What was searched instead, for a follow-up question."
    )
    cached: bool = Field(
        default=False, description="True if this is a stored result of an earlier real run."
    )
    cached_at: str | None = Field(default=None, description="When the cached run happened.")
    cache_source: Literal["sample", "recent"] | None = None
    scope: Scope = "samples"
    conversation_id: UUID | None = Field(
        default=None, description="Conversation this turn was saved to (session requests only)."
    )
    history_saved: bool | None = Field(
        default=None,
        description="Session requests: whether the turn was saved (false: quota or outage).",
    )
    usage: UsageSummary | None = Field(
        default=None, description="What the run that produced this answer cost (null: unknown)."
    )
    timings_ms: dict[str, float] | None = Field(
        default=None, description="Milliseconds per pipeline stage, plus the total."
    )


class ApprovedStep(BaseModel):
    tool: str
    input: dict[str, Any] = Field(default_factory=dict)


class AgentRunRequest(BaseModel):
    task: str = Field(min_length=1, max_length=1000, description="What the agent should do.")
    scope: Scope = Field(
        default="samples", description="Which documents the agent's search tool can see."
    )
    approved_tools: list[str] = Field(
        default_factory=list,
        max_length=10,
        description="Sensitive tools a human approved for this run (operator only on the demo).",
    )
    approved_steps: list[ApprovedStep] | None = Field(
        default=None,
        max_length=10,
        description="What the human saw: the steps of `pending_approval`. The plan is made again, "
        "and if it has another sensitive step or input, the run waits for approval again. "
        "Without this field, an approved tool may run with any input.",
    )
    conversation_id: UUID | None = Field(
        default=None, description="Continue this conversation, as in /query (session only)."
    )
    history: list[Turn] = Field(
        default_factory=list,
        max_length=3,
        description="The last turns, if the conversation is not saved on the server.",
    )


class SampleRecord(BaseModel):
    name: str


class SampleContent(SampleRecord):
    content: str


class SearchResponse(BaseModel):
    query: str
    retrieval_mode: str
    chunks: list[ChunkView]


class DemoInfo(BaseModel):
    demo_mode: bool
    llm_configured: bool
    model: str
    retrieval_mode: str
    sample_questions: list[str]
    limits: dict[str, float | int]
    budget: dict[str, int | str] | None
    features: dict[str, bool] = Field(
        default_factory=dict,
        description="What this server offers: sessions (uploads + history), agent, streaming.",
    )


class IngestRequest(BaseModel):
    reset: bool = Field(
        default=True, description="Rebuild the index from scratch rather than appending."
    )


class IngestResponse(BaseModel):
    documents: int = Field(description="Documents found in the docs directory.")
    chunks: int = Field(description="Chunks embedded and written during this run.")
    index_size: int = Field(description="Total chunks in the index after this run.")
    added_documents: int = 0
    updated_documents: int = 0
    skipped_documents: int = Field(default=0, description="Unchanged documents not re-embedded.")


class ErrorResponse(BaseModel):
    """Body of every non-validation error response."""

    error: str = Field(description="Stable, machine-readable error code.")
    detail: str = Field(description="Human-readable, client-safe message.")
    request_id: str | None = Field(default=None, description="Correlates with server logs.")


class HealthResponse(BaseModel):
    status: str
    version: str
    llm_configured: bool
    embedding_model: str
    vector_backend: str
    index_size: int
    demo_mode: bool = False
    # "disabled" (no database configured), else the last observed state. Health
    # never queries the database itself (it must stay fast and I/O-free).
    persistence: Literal["disabled", "unknown", "ok", "unavailable"] = "disabled"
