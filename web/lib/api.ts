// The SCRAG API's endpoints (/api/v1), typed.
import { ConnectionMonitor } from "./connection.ts";
import { createTransport } from "./transport.ts";
import type {
  AgentRunResult,
  ConversationDetail,
  ConversationRecord,
  DemoInfo,
  DocumentRecord,
  DocumentUpload,
  Health,
  HistoryTurn,
  PipelineEvent,
  PlanStep,
  QueryResponse,
  Scope,
  SearchResponse,
  SessionCreated,
  SessionInfo,
  TraceEvent,
} from "./types.ts";

export const API_BASE = (process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000").replace(/\/+$/, "");

const transport = createTransport(API_BASE, { onContact: () => connection.contact() });

/** Whether the server answers. The free host puts it to sleep when nobody visits. */
export const connection: ConnectionMonitor = new ConnectionMonitor((signal) =>
  transport.json<Health>("/health", { timeoutMs: 20_000, signal }),
);

interface RunBody {
  scope: Scope;
  conversation_id: string | null;
  history: HistoryTurn[];
}

interface RunOptions<P> {
  token: string | null;
  signal: AbortSignal;
  onProgress: (event: P) => void;
}

const { json, stream } = transport;
const segment = encodeURIComponent;

export const api = {
  demo: () => json<DemoInfo>("/demo", { timeoutMs: 20_000 }),

  // A server or an answer of an older version lacks fields: see lib/responses.ts.
  query: (body: RunBody & { query: string; use_cache: boolean }, options: RunOptions<PipelineEvent>) =>
    stream<Partial<QueryResponse>, PipelineEvent>("/query/stream", body, options),
  agent: (body: RunBody & { task: string; approved_tools: string[]; approved_steps: Pick<PlanStep, "tool" | "input">[] }, options: RunOptions<TraceEvent | PipelineEvent>) =>
    stream<Partial<AgentRunResult>, TraceEvent | PipelineEvent>("/agent/run/stream", body, options),
  search: (body: { query: string; scope: Scope }, token: string | null, signal: AbortSignal) =>
    json<SearchResponse>("/search", { body, token, signal }),

  samples: () => json<{ name: string }[]>("/samples"),
  sample: (name: string) =>
    json<{ name: string; content: string }>(`/samples/${name.split("/").map(segment).join("/")}`),

  createSession: () => json<SessionCreated>("/sessions", { method: "POST" }),
  session: (token: string) => json<SessionInfo>("/sessions/me", { token }),
  deleteSession: (token: string) => json<void>("/sessions/me", { method: "DELETE", token }),

  documents: (token: string) => json<DocumentRecord[]>("/documents", { token }),
  documentContent: (token: string, id: string) =>
    json<{ id: string; filename: string; content: string }>(`/documents/${segment(id)}/content`, { token }),
  upload: (token: string, file: File, signal: AbortSignal) => {
    const form = new FormData();
    form.append("file", file);
    return json<DocumentUpload>("/documents", { body: form, token, timeoutMs: 90_000, signal });
  },
  deleteDocument: (token: string, id: string, keepalive = false) =>
    json<void>(`/documents/${segment(id)}`, { method: "DELETE", token, keepalive }),

  conversations: (token: string) => json<ConversationRecord[]>("/conversations", { token }),
  conversation: (token: string, id: string) => json<ConversationDetail>(`/conversations/${segment(id)}`, { token }),
  renameConversation: (token: string, id: string, title: string) =>
    json<ConversationRecord>(`/conversations/${segment(id)}`, { method: "PATCH", body: { title }, token }),
  deleteConversation: (token: string, id: string, keepalive = false) =>
    json<void>(`/conversations/${segment(id)}`, { method: "DELETE", token, keepalive }),
};
