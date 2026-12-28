// The API's contract as far as the page uses it, in memory. Each test has one of its own and
// can put it into any state: asleep, out of budget, holding a run at some stage.
import { createServer, type IncomingMessage, type Server, type ServerResponse } from "node:http";
import type { AddressInfo } from "node:net";
import type { ConversationDetail, DocumentRecord, PipelineEvent, QueryResponse, Scope, TraceEvent } from "../lib/types.ts";
import {
  SAMPLE_NAMES,
  SAMPLE_QUESTIONS,
  WHICH_CONSTANT,
  WHICH_CONSTANT_ALONE,
  agentRun,
  answerTo,
  sampleText,
} from "./answers.ts";

export interface Call {
  method: string;
  path: string;
  token: string | null;
  body: Record<string, unknown>;
  /** The page closed the connection before the answer was complete. */
  aborted: boolean;
}

interface Session {
  documents: (DocumentRecord & { content: string })[];
  conversations: ConversationDetail[];
}

const REQUEST_ID = "0123456789abcdef";

const wait = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

class Refused extends Error {
  readonly status: number;
  readonly code: string;
  readonly retryAfter: number | null;
  constructor(status: number, code: string, message: string, retryAfter: number | null = null) {
    super(message);
    this.status = status;
    this.code = code;
    this.retryAfter = retryAfter;
  }
}

export class FakeApi {
  readonly calls: Call[] = [];
  readonly sessions = new Map<string, Session>();
  demoMode = true;
  hasDatabase = true;
  /** Between two progress events. */
  stepMs = 15;
  /** The second search of a run fails, as when the database is away. */
  secondSearchFails = false;
  live = { remaining: 24, client_remaining: 9 };
  /** One-time refusals, by path. */
  readonly refusals: { path: string; method: string; error: Refused }[] = [];
  private gate: { stage: string; opened: Promise<void> } | null = null;
  private sleeping: Promise<void> | null = null;
  /** Answer an upload of the same file with the document that is there, like the server. */
  sameTextIsKept = false;
  private server: Server | null = null;
  private lastId = 0;
  private held: { method: string; path: string; opened: Promise<void> } | null = null;
  private late: { method: string; path: string; opened: Promise<void> } | null = null;

  async start(): Promise<string> {
    this.server = createServer((request, response) => void this.handle(request, response));
    await new Promise<void>((resolve) => this.server!.listen(0, "127.0.0.1", resolve));
    return `http://127.0.0.1:${(this.server.address() as AddressInfo).port}`;
  }

  async stop(): Promise<void> {
    this.server?.closeAllConnections();
    await new Promise((resolve) => this.server?.close(resolve));
  }

  /** Holds every run before it reports this stage, until the returned function is called. */
  holdAt(stage: PipelineEvent["stage"] | TraceEvent["stage"]): () => void {
    let open = () => {};
    this.gate = { stage, opened: new Promise((resolve) => (open = resolve)) };
    return () => {
      this.gate = null;
      open();
    };
  }

  /** Holds the requests to this path until the returned function is called. */
  hold(method: string, path: string): () => void {
    let open = () => {};
    this.held = { method, path, opened: new Promise((resolve) => (open = resolve)) };
    return () => {
      this.held = null;
      open();
    };
  }

  /** Answers the next request to this path at once, but the answer is under way until the function is called. */
  delay(method: string, path: string): () => void {
    let open = () => {};
    this.late = { method, path, opened: new Promise((resolve) => (open = resolve)) };
    return () => open();
  }

  /** Like the free host: requests get no answer until it has started. */
  sleep(): () => void {
    let wake = () => {};
    this.sleeping = new Promise((resolve) => (wake = resolve));
    return () => {
      this.sleeping = null;
      wake();
    };
  }

  refuse(path: string, status: number, code: string, message = "", retryAfter: number | null = null, method = "POST"): void {
    this.refusals.push({ path, method, error: new Refused(status, code, message, retryAfter) });
  }

  count(method: string, path: string): number {
    return this.calls.filter((call) => call.method === method && call.path === path).length;
  }

  /** The newest request to this path. */
  last(path: string): Call | undefined {
    return [...this.calls].reverse().find((call) => call.path === path);
  }

  private id(): string {
    return `00000000-0000-4000-8000-${String(++this.lastId).padStart(12, "0")}`;
  }

  private async handle(request: IncomingMessage, response: ServerResponse): Promise<void> {
    response.setHeader("access-control-allow-origin", "http://127.0.0.1:3101");
    response.setHeader("access-control-allow-headers", "x-session-token, content-type");
    response.setHeader("access-control-allow-methods", "GET, POST, PATCH, DELETE");
    response.setHeader("access-control-expose-headers", "x-request-id, retry-after");
    if (request.method === "OPTIONS") return void response.writeHead(204).end();
    const chunks: Buffer[] = [];
    for await (const chunk of request) chunks.push(chunk as Buffer);
    const raw = Buffer.concat(chunks);
    const json = request.headers["content-type"]?.startsWith("application/json");
    const call: Call = {
      method: request.method ?? "GET",
      path: decodeURIComponent(new URL(request.url ?? "/", "http://x").pathname).replace("/api/v1", ""),
      token: (request.headers["x-session-token"] as string | undefined) ?? null,
      body: json ? (JSON.parse(raw.toString("utf8")) as Record<string, unknown>) : {},
      aborted: false,
    };
    this.calls.push(call);
    response.on("close", () => (call.aborted = !response.writableEnded));
    await this.sleeping;
    if (this.held?.method === call.method && this.held.path === call.path) await this.held.opened;
    try {
      const refusal = this.refusals.findIndex((r) => r.path === call.path && r.method === call.method);
      if (refusal !== -1) throw this.refusals.splice(refusal, 1)[0]!.error;
      if (call.path.endsWith("/stream")) return await this.stream(call, response);
      const result = this.answer(call, raw);
      const late = this.late;
      if (late?.method === call.method && late.path === call.path) {
        this.late = null;
        await late.opened;
      }
      if (result === undefined) return void response.writeHead(204).end();
      response.writeHead(200, { "content-type": "application/json" }).end(JSON.stringify(result));
    } catch (err) {
      if (!(err instanceof Refused)) throw err;
      response.writeHead(err.status, {
        "content-type": "application/json",
        "x-request-id": REQUEST_ID,
        ...(err.retryAfter === null ? {} : { "retry-after": String(err.retryAfter) }),
      });
      response.end(JSON.stringify({ error: err.code, detail: err.message, request_id: REQUEST_ID }));
    }
  }

  private session(call: Call): Session {
    const session = this.sessions.get(call.token ?? "");
    if (!session) throw new Refused(401, "session_required", "A valid session is required.");
    return session;
  }

  // --- everything but runs -----------------------------------------------------------------------
  private answer(call: Call, raw: Buffer): unknown {
    const { method, path } = call;
    const [, resource = "", id = ""] = path.split("/");
    const limits = { max_documents: 5, upload_max_bytes: 1_000_000 };
    const expires_at = new Date(Date.now() + 24 * 3600_000).toISOString();
    if (path === "/health") return { status: "ok" };
    if (path === "/demo") {
      return {
        demo_mode: this.demoMode,
        llm_configured: true,
        model: "qwen/qwen3.8-27b",
        retrieval_mode: "hybrid",
        sample_questions: SAMPLE_QUESTIONS,
        limits: { max_query_chars: 300, rate_limit_per_minute: 6, agent_budget_cost: 2 },
        budget: this.demoMode ? { limit: 30, ...this.live, resets_at: new Date(Date.now() + 4.5 * 3600_000).toISOString() } : null,
        features: { sessions: this.hasDatabase, agent: true, streaming: true },
      };
    }
    if (resource === "samples") {
      if (!id) return SAMPLE_NAMES.map((name) => ({ name }));
      return { name: id, content: sampleText(id) };
    }
    if (path === "/search") {
      const { used_chunks, rejected_chunks } = answerTo(String(call.body.query), { cached: false, upload: null });
      const all = [...used_chunks, ...rejected_chunks].map((chunk) => ({ ...chunk, guardrail_score: null }));
      return { query: call.body.query, retrieval_mode: "hybrid", chunks: all };
    }
    if (path === "/sessions") {
      const token = `token-${this.id()}`;
      this.sessions.set(token, { documents: [], conversations: [] });
      return { session_id: this.id(), token, expires_at, limits };
    }
    const session = this.session(call);
    if (path === "/sessions/me") {
      if (method === "DELETE") return void this.sessions.delete(call.token!);
      return { session_id: "s", expires_at, limits };
    }
    if (resource === "documents") {
      if (method === "POST") return this.upload(session, raw);
      const index = session.documents.findIndex((doc) => doc.id === id);
      if (method === "GET" && !id) {
        for (const doc of session.documents) if (doc.status !== "failed") doc.status = "ready";
        return session.documents.map(({ content, ...doc }) => doc);
      }
      if (index === -1) throw new Refused(404, "not_found", "Not found.");
      if (method === "DELETE") return void session.documents.splice(index, 1);
      const { filename, content } = session.documents[index]!;
      return { id, filename, content };
    }
    if (resource === "conversations") {
      if (!id) return session.conversations.map(({ messages, ...record }) => record);
      const index = session.conversations.findIndex((conversation) => conversation.id === id);
      if (index === -1) throw new Refused(404, "not_found", "Not found.");
      if (method === "DELETE") return void session.conversations.splice(index, 1);
      if (method === "PATCH") session.conversations[index]!.title = String(call.body.title);
      return session.conversations[index];
    }
    throw new Refused(404, "http_error", "Not Found");
  }

  private upload(session: Session, raw: Buffer): unknown {
    const form = raw.toString("utf8");
    const filename = /filename="([^"]+)"/.exec(form)?.[1] ?? "file.txt";
    const content = form.slice(form.indexOf("\r\n\r\n") + 4, form.lastIndexOf("\r\n--"));
    const same = this.sameTextIsKept && session.documents.find((doc) => doc.content === content);
    if (same) return { document: { ...same, content: undefined }, job_id: null, duplicate: true };
    if (session.documents.length >= 5) throw new Refused(409, "session_quota_exceeded", "A session can hold 5 documents. Delete one first.");
    if (content.includes("%broken%")) throw new Refused(422, "unreadable_document", "The file could not be read as text (empty, encrypted or malformed).");
    const document = {
      id: this.id(),
      filename,
      size_bytes: content.length,
      status: "processing" as const,
      error: null,
      chunk_count: 1,
      created_at: new Date().toISOString(),
      content,
    };
    session.documents.push(document);
    return { document, job_id: this.id(), duplicate: false };
  }

  // --- runs --------------------------------------------------------------------------------------
  private async stream(call: Call, response: ServerResponse): Promise<void> {
    const { body } = call;
    const agent = call.path.startsWith("/agent");
    const session = call.token ? this.session(call) : null;
    if (body.scope !== "samples" && !session) throw new Refused(401, "session_required", "A valid session is required.");
    const question = String(agent ? body.task : body.query);
    const follows = question === WHICH_CONSTANT && (body.history as unknown[]).length > 0;
    const sent = follows ? WHICH_CONSTANT_ALONE : question;
    const own = session?.documents[0];
    const cached = !agent && body.use_cache === true && SAMPLE_QUESTIONS.includes(question);
    const cost = agent ? 2 : cached ? 0 : 1;
    if (this.demoMode && cost > this.live.remaining) throw new Refused(429, "demo_budget_exhausted", "Used up.", 3600);
    this.live = { remaining: this.live.remaining - cost, client_remaining: this.live.client_remaining - cost };

    const run = agent
      ? agentRun(sent, body.approved_tools as string[])
      : answerTo(sent, { cached, upload: own ? { name: own.filename, text: own.content } : null });
    const events: (PipelineEvent | TraceEvent)[] = follows ? [{ stage: "rewrite", status: "done", query: sent, ms: 420 }] : [];
    events.push(...("trace" in run ? run.trace : cached ? [{ stage: "cache" as const, status: "hit" }] : pipelineEvents(run)));
    if (this.secondSearchFails && "searches" in run) {
      const [second] = run.searches.splice(1);
      const at = events.findIndex((event) => "search" in event && event.search === 2);
      if (second) events.splice(at, 2, { stage: "retrieve", status: "error", search: 2, reason: second.reason, query: second.query, count: 0 });
    }

    response.writeHead(200, { "content-type": "text/event-stream" });
    response.write(": ping\n\n");
    for (const event of events) {
      await wait(this.stepMs);
      if (this.gate?.stage === event.stage) await this.gate.opened;
      if (response.destroyed) return;
      response.write(`event: progress\ndata: ${JSON.stringify(event)}\n\n`);
    }
    await wait(this.stepMs);
    if (response.destroyed) return;
    const scope = body.scope as Scope;
    const result = { ...run, ...("trace" in run ? {} : { scope }), standalone_question: follows ? sent : null };
    if (session) {
      const now = new Date().toISOString();
      let conversation = session.conversations.find((c) => c.id === body.conversation_id);
      if (!conversation) {
        conversation = { id: this.id(), title: question, created_at: now, updated_at: now, message_count: 0, messages: [] };
        session.conversations.unshift(conversation);
      }
      const { answer, ...rest } = result;
      const metadata = "trace" in run ? { kind: "agent", scope, agent: rest } : { kind: "query", scope, response: rest };
      conversation.messages.push(
        { id: ++this.lastId, role: "user", content: question, metadata: {}, created_at: now },
        { id: ++this.lastId, role: "assistant", content: answer ?? "", metadata: metadata as never, created_at: now },
      );
      conversation.updated_at = now;
      conversation.message_count += 2;
      Object.assign(result, { conversation_id: conversation.id, history_saved: true });
    }
    response.end(`event: result\ndata: ${JSON.stringify(result)}\n\n`);
  }
}

function pipelineEvents(run: QueryResponse): PipelineEvent[] {
  const events: PipelineEvent[] = [];
  run.searches.forEach(({ query, reason, found, kept }, i) => {
    const search = i + 1;
    events.push({ stage: "retrieve", status: "done", search, reason, query, count: found, ms: 38 });
    if (found) events.push({ stage: "guardrail", status: "done", search, kept, of: found, sufficient: search === run.searches.length, ms: 610 });
  });
  for (const attempt of run.attempt_history) {
    if (attempt.abstained && !run.used_chunks.length) break; // it is not even asked for an answer
    const supported = attempt.claims.filter((claim) => claim.supported).length;
    events.push({ stage: "generate", status: "started", attempt: attempt.number });
    events.push({ stage: "generate", status: "done", attempt: attempt.number, ms: 1240 });
    events.push({
      stage: "evaluate",
      status: "ok",
      attempt: attempt.number,
      score: attempt.score,
      passed: supported === attempt.claims.length,
      abstained: attempt.abstained,
      claims: attempt.claims.length,
      supported,
      ms: 1480,
    });
  }
  return events;
}
