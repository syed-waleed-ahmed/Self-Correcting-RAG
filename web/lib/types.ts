// The SCRAG API's data (/api/v1), as in src/scrag/models.py, src/scrag/persistence/records.py
// and src/scrag/orchestration/workflow.py. Answers pass through lib/responses.ts, which fills
// in what an older server or an answer recorded by one leaves out.

// --- answers -------------------------------------------------------------------------
export type Scope = "samples" | "session" | "all";
export type EvaluationStatus = "ok" | "error" | "invalid";
export type ResultStatus = "passed" | "below_threshold" | "abstained" | "unavailable" | "skipped";

export interface Claim {
  text: string;
  supported: boolean;
  documents: number[];
}

export interface Attempt {
  number: number;
  answer: string;
  score: number | null;
  explanation: string;
  evaluation_status: EvaluationStatus;
  abstained: boolean;
  claims: Claim[];
  missing: string;
  citations: number[];
  judge_model: string | null;
  truncated: boolean;
}

export interface ChunkView {
  source: string;
  text: string;
  score: number;
  fusion_score: number | null;
  keyword_score: number | null;
  /** Only if the server has a reranking model. */
  rerank_score?: number | null;
  guardrail_score: number | null;
}

export interface Search {
  query: string;
  reason: "question" | "insufficient" | "incomplete";
  found: number;
  kept: number;
}

/** What one run cost: tokens as the provider reports them, and an estimate if prices are configured. */
export interface UsageSummary {
  llm_calls: number;
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  by_model: Record<string, { calls: number; prompt_tokens: number; completion_tokens: number }>;
  estimated_cost_usd: number | null;
}

export interface QueryResponse {
  query: string;
  answer: string;
  evaluation_score: number | null;
  evaluation_explanation: string;
  evaluation_status: ResultStatus;
  attempts: number;
  best_attempt: number;
  attempt_history: Attempt[];
  used_chunks: ChunkView[];
  rejected_chunks: ChunkView[];
  searches: Search[];
  guardrail_failed: boolean;
  standalone_question: string | null;
  cached: boolean;
  cached_at: string | null;
  cache_source: "sample" | "recent" | null;
  scope: Scope;
  conversation_id: string | null;
  history_saved: boolean | null;
  usage: UsageSummary | null;
  timings_ms: Record<string, number> | null;
}

export interface SearchResponse {
  query: string;
  retrieval_mode: string;
  chunks: ChunkView[];
}

/** An earlier question with its answer, sent along so that a follow-up is understood. */
export interface HistoryTurn {
  question: string;
  answer: string;
}

/** One progress event of /query/stream. */
export interface PipelineEvent {
  stage: "cache" | "rewrite" | "retrieve" | "guardrail" | "generate" | "evaluate";
  status: string;
  attempt?: number;
  search?: number;
  reason?: Search["reason"];
  query?: string;
  count?: number;
  kept?: number;
  of?: number;
  sufficient?: boolean | null;
  score?: number | null;
  passed?: boolean;
  abstained?: boolean;
  claims?: number;
  supported?: number;
  source?: string;
  ms?: number;
}

// --- agent ---------------------------------------------------------------------------------
export interface PlanStep {
  tool: string;
  input: Record<string, unknown>;
  purpose: string;
}

export interface ToolCall {
  tool: string;
  input: Record<string, unknown>;
  status: "ok" | "denied" | "needs_approval" | "invalid_input" | "timeout" | "error";
  output: unknown;
  error: string | null;
  latency_ms: number;
}

/** One progress event of /agent/run/stream, except for a "rewrite" (a PipelineEvent). */
export interface TraceEvent {
  seq: number;
  stage: "plan" | "approval" | "tool" | "synthesize" | "verify" | "limit";
  name: string;
  status: string;
  latency_ms: number;
  detail: string;
}

export interface Verification {
  score: number | null;
  explanation: string;
  status: string;
  passed: boolean;
  abstained: boolean;
  claims: Claim[];
  missing: string;
  judge_model: string | null;
}

export interface Evidence {
  source: string;
  text: string;
}

export interface AgentRunResult {
  task: string;
  status: "completed" | "awaiting_approval" | "failed";
  answer: string | null;
  plan: PlanStep[];
  plan_source: "planner" | "fallback";
  steps: { index: number; purpose: string; call: ToolCall }[];
  pending_approval: PlanStep[];
  evidence: Evidence[];
  citations: number[];
  verification: Verification | null;
  attempts: number;
  best_attempt: number;
  trace: TraceEvent[];
  usage: Partial<UsageSummary> & { llm_calls_made?: number };
  limits: { max_steps?: number; max_llm_calls?: number; timeout_s?: number };
  error: string | null;
  standalone_question: string | null;
  conversation_id: string | null;
  history_saved: boolean | null;
}

// --- server ------------------------------------------------------------------------------
export interface Health {
  status: string;
  version: string;
  llm_configured: boolean;
  index_size: number;
  demo_mode: boolean;
  persistence?: "disabled" | "unknown" | "ok" | "unavailable";
}

export interface Budget {
  limit: number;
  remaining: number;
  resets_at: string;
  /** This visitor's own share of today's live runs. */
  client_remaining?: number;
}

export interface DemoInfo {
  demo_mode: boolean;
  llm_configured: boolean;
  model: string;
  retrieval_mode: string;
  sample_questions: string[];
  limits: Record<string, number>;
  budget: Budget | null;
  features?: { sessions?: boolean; agent?: boolean; streaming?: boolean };
}

// --- sessions, documents, conversations -------------------------------------------------------
export interface SessionCreated {
  session_id: string;
  token: string;
  expires_at: string;
  limits: Record<string, number>;
}

export interface SessionInfo {
  session_id: string;
  expires_at: string;
  limits: Record<string, number>;
}

export type DocumentStatus = "queued" | "processing" | "ready" | "failed";

export interface DocumentRecord {
  id: string;
  filename: string;
  size_bytes: number;
  status: DocumentStatus;
  error: string | null;
  chunk_count: number;
  created_at: string;
}

export interface DocumentUpload {
  document: DocumentRecord;
  job_id: string | null;
  duplicate: boolean;
}

export interface ConversationRecord {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
  message_count: number;
}

export interface MessageRecord {
  id: number;
  role: "user" | "assistant";
  content: string;
  metadata: {
    kind?: "query" | "agent";
    scope?: Scope;
    /** The QueryResponse or AgentRunResult without its question and answer. */
    response?: Record<string, unknown>;
    agent?: Record<string, unknown>;
    // All that a server before 0.8.0 stored beside the scope.
    evaluation_status?: ResultStatus;
    evaluation_score?: number | null;
    attempts?: number;
    cached?: boolean;
    sources?: string[];
  };
  created_at: string;
}

export interface ConversationDetail extends ConversationRecord {
  messages: MessageRecord[];
}
