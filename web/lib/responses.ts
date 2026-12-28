// Fills in what an answer lacks when an older server gave it, or recorded it (the sample
// questions' answers, saved conversations), so that the rest of the app needs no exceptions.
import type { AgentRunResult, Attempt, Evidence, MessageRecord, QueryResponse, Scope } from "./types.ts";

type Raw = Record<string, unknown>;

const ATTEMPT: Omit<Attempt, "number" | "answer"> = {
  score: null,
  explanation: "",
  evaluation_status: "ok",
  abstained: false,
  claims: [],
  missing: "",
  citations: [],
  judge_model: null,
  truncated: false,
};

const VERIFICATION = { abstained: false, claims: [], missing: "", judge_model: null };

export function completeQuery(raw: Partial<QueryResponse>): QueryResponse {
  return {
    query: "",
    answer: "",
    evaluation_score: null,
    evaluation_explanation: "",
    evaluation_status: "unavailable",
    attempts: 0,
    best_attempt: 0,
    guardrail_failed: false,
    standalone_question: null,
    cached: false,
    cached_at: null,
    cache_source: null,
    scope: "samples",
    conversation_id: null,
    history_saved: null,
    usage: null,
    timings_ms: null,
    ...raw,
    attempt_history: (raw.attempt_history ?? []).map((attempt) => ({ ...ATTEMPT, ...attempt })),
    used_chunks: raw.used_chunks ?? [],
    rejected_chunks: raw.rejected_chunks ?? [],
    searches: raw.searches ?? [],
  };
}

export function completeAgent(raw: Partial<AgentRunResult>): AgentRunResult {
  const steps = raw.steps ?? [];
  return {
    task: "",
    status: "completed",
    plan: [],
    plan_source: "planner",
    pending_approval: [],
    citations: [],
    attempts: 0,
    best_attempt: 0,
    trace: [],
    usage: {},
    limits: {},
    error: null,
    standalone_question: null,
    conversation_id: null,
    history_saved: null,
    ...raw,
    steps,
    // Before 0.8.0 the evidence was cited as [S1] and had to be collected from the steps.
    answer: raw.evidence ? (raw.answer ?? null) : (raw.answer?.replace(/\[S(\d+)\]/g, "[$1]") ?? null),
    evidence: raw.evidence ?? evidenceFromSteps(steps),
    verification: raw.verification ? { ...VERIFICATION, ...raw.verification } : null,
  };
}

/** One document per search hit, one per other tool: the order in which the server numbered them. */
function evidenceFromSteps(steps: AgentRunResult["steps"]): Evidence[] {
  return steps.flatMap(({ call }) => {
    if (call.status !== "ok") return [];
    if (call.tool === "document_search" && Array.isArray(call.output)) {
      return (call.output as Raw[]).map((hit) => ({ source: String(hit?.source ?? ""), text: String(hit?.text ?? "") }));
    }
    return [{ source: `tool:${call.tool}`, text: JSON.stringify(call.output ?? null) }];
  });
}

export interface SavedTurn {
  question: string;
  askedAt: string;
  scope: Scope;
  query: QueryResponse | null;
  agent: AgentRunResult | null;
  /** All that a server before 0.8.0 kept of the passages: their documents' names. */
  sourceNames: string[];
}

/** The questions and answers of a saved conversation (user, assistant, user, assistant, ...). */
export function turnsFromMessages(messages: MessageRecord[]): SavedTurn[] {
  const turns: SavedTurn[] = [];
  messages.forEach((message, i) => {
    if (message.role !== "user") return;
    const reply = messages[i + 1]?.role === "assistant" ? messages[i + 1] : undefined;
    const turn: SavedTurn = {
      question: message.content,
      askedAt: message.created_at,
      scope: reply?.metadata.scope ?? "samples",
      query: null,
      agent: null,
      sourceNames: [],
    };
    if (reply) {
      const { kind, response, agent, ...older } = reply.metadata;
      const saved = { conversation_id: null, history_saved: true };
      if (kind === "agent") {
        turn.agent = completeAgent({ ...agent, ...saved, task: message.content, answer: reply.content });
      } else {
        turn.query = completeQuery({
          ...(response ?? {
            scope: turn.scope,
            evaluation_status: older.evaluation_status,
            evaluation_score: older.evaluation_score,
            attempts: older.attempts,
            cached: older.cached,
          }),
          ...saved,
          query: message.content,
          answer: reply.content,
        });
        if (!response) turn.sourceNames = older.sources ?? [];
      }
    }
    turns.push(turn);
  });
  return turns;
}
