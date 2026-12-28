// The conversations of this page and everything that happened in them. A turn owns its
// question, its settings and its result, so an answer can never end up under another
// question, and a retry repeats what was asked, not what the composer is set to now.
import type { SavedTurn } from "./responses.ts";
import type {
  AgentRunResult,
  ConversationRecord,
  HistoryTurn,
  PipelineEvent,
  PlanStep,
  QueryResponse,
  Scope,
  SearchResponse,
  TraceEvent,
} from "./types.ts";

export type Mode = "auto" | "search" | "agent";
export type ProgressEvent = PipelineEvent | TraceEvent;

export interface Turn {
  id: string;
  question: string;
  mode: Mode;
  scope: Scope;
  /** Asked for a new run: no recorded or recent answer. */
  live: boolean;
  /** Sent in place of the question: what a follow-up stands for, if that is known already. */
  sentAs: string | null;
  approvedTools: string[];
  /** What the person saw when they approved it: nothing else may change something. */
  approvedSteps: Pick<PlanStep, "tool" | "input">[];
  state: "waiting" | "running" | "done" | "stopped" | "failed";
  askedAt: string;
  events: ProgressEvent[];
  query: QueryResponse | null;
  agent: AgentRunResult | null;
  search: SearchResponse | null;
  sourceNames: string[];
  error: { code: string; message: string } | null;
}

export interface Thread {
  id: string;
  /** The saved conversation on the server; null while it exists only in this page. */
  serverId: string | null;
  title: string;
  /** Named by the person, so the server's title must not replace it. */
  renamed: boolean;
  turns: Turn[];
  /** False for a saved conversation that has not been opened yet. */
  loaded: boolean;
  updatedAt: string;
  /** Deleted, but it can still be undone. */
  hidden: boolean;
}

export interface ThreadsState {
  threads: Thread[];
  /** null: a new conversation, which gets its thread with the first question. */
  activeId: string | null;
}

export type ThreadsAction =
  | { type: "ask"; threadId: string; turn: Turn }
  | { type: "restart"; threadId: string; turn: Turn }
  | { type: "started" | "stopped"; threadId: string; turnId: string }
  | { type: "progress"; threadId: string; turnId: string; event: ProgressEvent }
  | {
      type: "finished";
      threadId: string;
      turnId: string;
      result: Partial<Pick<Turn, "query" | "agent" | "search">>;
      serverId: string | null;
      at: string;
    }
  | { type: "failed"; threadId: string; turnId: string; error: { code: string; message: string } }
  | { type: "open"; threadId: string | null }
  | { type: "synced"; records: ConversationRecord[] }
  | { type: "loaded"; threadId: string; turns: Turn[] }
  | { type: "renamed"; threadId: string; title: string }
  | { type: "hidden"; threadId: string; hidden: boolean }
  | { type: "removed"; threadId: string }
  | { type: "detached"; threadId: string }
  | { type: "sessionEnded" }
  | { type: "cleared" };

export const NO_THREADS: ThreadsState = { threads: [], activeId: null };

const TITLE_CHARS = 80;

export function titleFrom(question: string): string {
  const title = question.split(/\s+/).filter(Boolean).join(" ");
  return title.length <= TITLE_CHARS ? title : `${title.slice(0, TITLE_CHARS - 1).trimEnd()}…`;
}

export function isRunning(turn: Turn | undefined): boolean {
  return turn?.state === "waiting" || turn?.state === "running";
}

export function newTurn(
  id: string,
  ask: Pick<Turn, "question" | "mode" | "scope"> & Partial<Pick<Turn, "live" | "sentAs" | "approvedTools" | "approvedSteps">>,
  askedAt: string,
): Turn {
  return {
    live: false,
    sentAs: null,
    approvedTools: [],
    approvedSteps: [],
    state: "waiting",
    events: [],
    query: null,
    agent: null,
    search: null,
    sourceNames: [],
    error: null,
    ...ask,
    id,
    askedAt,
  };
}

export function turnFromSaved(id: string, saved: SavedTurn): Turn {
  return {
    ...newTurn(
      id,
      { question: saved.question, mode: saved.agent ? "agent" : "auto", scope: saved.scope },
      saved.askedAt,
    ),
    state: "done",
    query: saved.query,
    agent: saved.agent,
    sourceNames: saved.sourceNames,
  };
}

/** What a follow-up searches unless the person chooses otherwise: what the last question did. */
export function scopeOf(thread: Thread | undefined): Scope | null {
  return thread?.turns.at(-1)?.scope ?? null;
}

/** What can be searched of what is wanted. `hasDocuments` is null while that is not known yet. */
export function searchable(wanted: Scope, hasDocuments: boolean | null): Scope {
  return hasDocuments === false ? "samples" : wanted;
}

/**
 * Where a conversation is kept: on the server, in this page only, or some of its questions
 * here and some there, because it began before there was a session or contains a search.
 */
export function keptWhere(thread: Pick<Thread, "serverId" | "turns">): "server" | "page" | "both" {
  if (!thread.serverId) return "page";
  const lost = thread.turns.some((turn) => turn.state === "done" && !(turn.query ?? turn.agent)?.history_saved);
  return lost ? "both" : "server";
}

/** Its copy on the server is gone, and the answers in it are not saved any more. */
function cutOff(thread: Thread): Thread {
  const turns = thread.turns.map((turn) => ({
    ...turn,
    query: turn.query && { ...turn.query, history_saved: false },
    agent: turn.agent && { ...turn.agent, history_saved: false },
  }));
  return { ...thread, serverId: null, turns };
}

function changeThread(state: ThreadsState, id: string, change: (thread: Thread) => Thread): ThreadsState {
  return { ...state, threads: state.threads.map((thread) => (thread.id === id ? change(thread) : thread)) };
}

function changeTurn(state: ThreadsState, threadId: string, turnId: string, change: Partial<Turn>): ThreadsState {
  return changeThread(state, threadId, (thread) => ({
    ...thread,
    // A turn that has ended stays as it is: an event may still arrive after a stop.
    turns: thread.turns.map((turn) => (turn.id === turnId && isRunning(turn) ? { ...turn, ...change } : turn)),
  }));
}

export function threadsReducer(state: ThreadsState, action: ThreadsAction): ThreadsState {
  switch (action.type) {
    case "ask": {
      const { threadId, turn } = action;
      if (!state.threads.some((thread) => thread.id === threadId)) {
        const thread: Thread = {
          id: threadId,
          serverId: null,
          title: titleFrom(turn.question),
          renamed: false,
          turns: [turn],
          loaded: true,
          updatedAt: turn.askedAt,
          hidden: false,
        };
        return { threads: [thread, ...state.threads], activeId: threadId };
      }
      return {
        ...changeThread(state, threadId, (thread) => ({
          ...thread,
          turns: [...thread.turns, turn],
          updatedAt: turn.askedAt,
        })),
        activeId: threadId,
      };
    }
    case "restart":
      return changeThread(state, action.threadId, (thread) => ({
        ...thread,
        turns: thread.turns.map((turn) => (turn.id === action.turn.id ? action.turn : turn)),
      }));
    case "started":
      return changeTurn(state, action.threadId, action.turnId, { state: "running" });
    case "stopped":
      return changeTurn(state, action.threadId, action.turnId, { state: "stopped" });
    case "failed":
      return changeTurn(state, action.threadId, action.turnId, { state: "failed", error: action.error });
    case "progress":
      return changeThread(state, action.threadId, (thread) => ({
        ...thread,
        turns: thread.turns.map((turn) =>
          turn.id === action.turnId && isRunning(turn) ? { ...turn, events: [...turn.events, action.event] } : turn,
        ),
      }));
    case "finished":
      return changeThread(
        changeTurn(state, action.threadId, action.turnId, { state: "done", ...action.result }),
        action.threadId,
        (thread) => ({ ...thread, serverId: action.serverId ?? thread.serverId, updatedAt: action.at }),
      );
    case "open":
      return { ...state, activeId: action.threadId };
    case "synced":
      return synced(state, action.records);
    case "loaded": // asked for twice, it arrives twice: something may have been asked in between
      return changeThread(state, action.threadId, (thread) =>
        thread.loaded ? thread : { ...thread, loaded: true, turns: action.turns },
      );
    case "renamed":
      return changeThread(state, action.threadId, (thread) => ({ ...thread, title: action.title, renamed: true }));
    case "hidden":
      return {
        ...changeThread(state, action.threadId, (thread) => ({ ...thread, hidden: action.hidden })),
        activeId: action.hidden && state.activeId === action.threadId ? null : state.activeId,
      };
    case "removed":
      return {
        threads: state.threads.filter((thread) => thread.id !== action.threadId),
        activeId: state.activeId === action.threadId ? null : state.activeId,
      };
    case "detached": // it is gone from the server (deleted in another tab), but still open here
      return changeThread(state, action.threadId, cutOff);
    case "sessionEnded": {
      // What was read or asked here can still be read; it is just not saved any more.
      const threads = state.threads
        .filter((thread) => thread.loaded)
        .map((thread) => (thread.serverId ? cutOff(thread) : thread));
      return { threads, activeId: threads.some((thread) => thread.id === state.activeId) ? state.activeId : null };
    }
    case "cleared":
      return NO_THREADS;
  }
}

/** The server's list is the truth about saved conversations; those of this page only stay. */
function synced(state: ThreadsState, records: ConversationRecord[]): ThreadsState {
  const known = new Map(state.threads.filter((t) => t.serverId).map((t) => [t.serverId, t]));
  const saved = records.map((record): Thread => {
    const thread = known.get(record.id);
    if (thread) return { ...thread, title: thread.renamed ? thread.title : record.title, updatedAt: record.updated_at };
    return {
      id: record.id,
      serverId: record.id,
      title: record.title,
      renamed: false,
      turns: [],
      loaded: false,
      updatedAt: record.updated_at,
      hidden: false,
    };
  });
  const here = state.threads.filter(
    // Deleted in another tab, or older than the list goes back: keep what is open. What was deleted
    // here stays known as well: it can still be undone, and a list from before may name it again.
    (t) =>
      !t.serverId || ((t.hidden || t.id === state.activeId) && !records.some((record) => record.id === t.serverId)),
  );
  const threads = [...here, ...saved].sort((a, b) => Date.parse(b.updatedAt) - Date.parse(a.updatedAt));
  return { ...state, threads };
}

/** Conversations to list, newest first, whose title contains the search text. */
export function listed(threads: Thread[], search: string): Thread[] {
  const words = search.toLowerCase().split(/\s+/).filter(Boolean);
  return threads.filter((t) => !t.hidden && words.every((word) => t.title.toLowerCase().includes(word)));
}

/** The text of a finished answer, or null if the turn has none (a search, a failed run). */
export function answerText(turn: Turn): string | null {
  return turn.query?.answer || turn.agent?.answer || null;
}

const HISTORY_TURNS = 3;
const HISTORY_CHARS = 4_000;

/** What a follow-up may refer to: the last answered questions before `turnId` (or of all). */
export function historyFor(thread: Thread | undefined, turnId?: string): HistoryTurn[] {
  const turns = thread?.turns ?? [];
  const end = turnId ? turns.findIndex((turn) => turn.id === turnId) : -1;
  return (end === -1 ? turns : turns.slice(0, end))
    .flatMap((turn) => {
      const answer = answerText(turn);
      const question = turn.query?.standalone_question ?? turn.agent?.standalone_question ?? turn.question;
      return answer ? [{ question, answer: answer.slice(0, HISTORY_CHARS) }] : [];
    })
    .slice(-HISTORY_TURNS);
}
