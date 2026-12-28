"use client";

// Everything the three panels share: the conversations and their runs, the documents, what the
// right panel shows, and what can still be undone. It lives above the pages, so an answer that
// is on its way survives a visit to the About page.

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { useApp } from "@/app/providers";
import { answerOf, checkText } from "@/lib/answers";
import { api, connection as monitor } from "@/lib/api";
import { ApiError, StoppedError, describeError, hasCode, isConnectionError } from "@/lib/errors";
import { completeAgent, completeQuery, turnsFromMessages } from "@/lib/responses";
import { inOrder, repeat } from "@/lib/tasks";
import {
  NO_THREADS,
  historyFor,
  isRunning,
  newTurn,
  scopeOf,
  searchable,
  threadsReducer,
  turnFromSaved,
  type Mode,
  type Thread,
  type ThreadsAction,
  type ThreadsState,
  type Turn,
} from "@/lib/threads";
import type { DocumentRecord, Scope } from "@/lib/types";
import { UploadQueue } from "@/lib/uploads";
import { useInspector, type Inspector } from "./inspector-state";
import { useUndo, type Undo } from "./undo";

type Ask = Pick<Turn, "question" | "mode" | "scope"> & Partial<Pick<Turn, "live" | "sentAs" | "approvedTools" | "approvedSteps">>;

interface WorkspaceState {
  threads: Thread[];
  active: Thread | null;
  /** The saved conversation that is being fetched, or why that failed. */
  opening: { id: string; error: string | null } | null;
  openThread: (id: string | null) => void;
  renameThread: (id: string, title: string) => void;
  deleteThread: (id: string) => void;

  draft: string;
  setDraft: (text: string) => void;
  mode: Mode;
  setMode: (mode: Mode) => void;
  scope: Scope;
  setScope: (scope: Scope) => void;
  /** The person's documents were to be searched, but there are none any more. */
  documentsGone: boolean;
  ask: (ask: Ask) => void;
  /** Runs the turn again with its own mode and scope: live, and as a new turn if it had a result. */
  retry: (turn: Turn) => void;
  stop: (turnId: string) => void;

  /** null: no session, or not loaded yet. */
  documents: DocumentRecord[] | null;
  /** null while that is not known yet. */
  hasDocuments: boolean | null;
  documentsError: string | null;
  uploads: UploadQueue;
  addFiles: (files: File[]) => void;
  deleteDocument: (doc: DocumentRecord) => void;
  /** The names of the built-in documents; null if this server can't list them. */
  samples: string[] | null;
  deleteEverything: () => Promise<void>;

  inspector: Inspector;
  undo: Undo;
  /** The last thing that happened, for screen readers. */
  announcement: string;
  announce: (text: string) => void;
}

const WorkspaceContext = createContext<WorkspaceState | null>(null);

export function useWorkspace(): WorkspaceState {
  const state = useContext(WorkspaceContext);
  if (!state) throw new Error("useWorkspace must be used inside <WorkspaceProvider>");
  return state;
}

const newId = () =>
  typeof crypto !== "undefined" && crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}-${Math.random()}`;

export function WorkspaceProvider({ children }: { children: ReactNode }) {
  const { connection, demo, refreshDemo, session, sessionLimits, currentSession, startSession, deleteSession, rejectSession } =
    useApp();
  const token = session?.token ?? null;

  const [state, setState] = useState<ThreadsState>(NO_THREADS);
  const latest = useRef<ThreadsState>(NO_THREADS); // what a run that takes seconds has to read
  const dispatch = useCallback((action: ThreadsAction) => {
    latest.current = threadsReducer(latest.current, action);
    setState(latest.current);
  }, []);

  const [opening, setOpening] = useState<WorkspaceState["opening"]>(null);
  const [draft, setDraft] = useState("");
  const [mode, setMode] = useState<Mode>("auto");
  const [wantedScope, setScope] = useState<Scope>("samples");
  const [announcement, announce] = useState("");
  const [allDocuments, setAllDocuments] = useState<DocumentRecord[] | null>(null);
  const [documentsError, setDocumentsError] = useState<string | null>(null);
  const [hiddenDocuments, setHiddenDocuments] = useState<ReadonlySet<string>>(new Set());
  const [samples, setSamples] = useState<string[] | null>(null);
  const runs = useRef(new Map<string, AbortController>()).current;
  /** The document whose deletion can still be undone, those whose deletion was sent, and its answers. */
  const deletion = useRef({
    pending: null as string | null,
    sent: new Set<string>(),
    answered: Promise.resolve() as Promise<unknown>,
  }).current;
  const lists = useRef({ threads: inOrder(), documents: inOrder() }).current;
  const inspector = useInspector();
  const undo = useUndo();
  const { showLatest } = inspector;

  const documents = useMemo(
    () => allDocuments?.filter((doc) => !hiddenDocuments.has(doc.id)) ?? null,
    [allDocuments, hiddenDocuments],
  );
  const hasDocuments = documents ? documents.length > 0 : token ? null : false;
  const scope = searchable(wantedScope, hasDocuments);
  const shownScope = useRef(scope);
  shownScope.current = scope;

  // --- conversations -------------------------------------------------------------------------
  const syncThreads = useCallback(async () => {
    const current = currentSession();
    if (!current) return;
    const isNewest = lists.threads();
    try {
      const records = await api.conversations(current.token);
      if (currentSession()?.token === current.token && isNewest()) dispatch({ type: "synced", records });
    } catch (err) {
      if (hasCode(err, "session_required")) rejectSession(current.token);
      /* otherwise the list stays as it is; the next answer refreshes it */
    }
  }, [currentSession, dispatch, lists, rejectSession]);

  /** Follow-ups search what the conversation did; a new one searches what the composer shows. */
  const show = useCallback(
    (id: string | null) => {
      dispatch({ type: "open", threadId: id });
      setScope(scopeOf(latest.current.threads.find((t) => t.id === id)) ?? shownScope.current);
    },
    [dispatch],
  );

  const openThread = useCallback(
    (id: string | null) => {
      show(id);
      setOpening(null);
      showLatest();
      const thread = latest.current.threads.find((t) => t.id === id);
      const current = currentSession();
      if (!thread || thread.loaded || !thread.serverId || !current) return;
      setOpening({ id: thread.id, error: null });
      api
        .conversation(current.token, thread.serverId)
        .then((detail) => {
          const turns = turnsFromMessages(detail.messages).map((saved) => turnFromSaved(newId(), saved));
          dispatch({ type: "loaded", threadId: thread.id, turns });
          if (latest.current.activeId === thread.id) show(thread.id);
          setOpening((now) => (now?.id === thread.id ? null : now));
        })
        .catch((err) => {
          if (hasCode(err, "session_required")) rejectSession(current.token);
          if (isConnectionError(err)) monitor.check();
          setOpening((now) => (now?.id === thread.id ? { id: thread.id, error: describeError(err) } : now));
        });
    },
    [currentSession, dispatch, rejectSession, show, showLatest],
  );

  const renameThread = useCallback(
    (id: string, title: string) => {
      const thread = latest.current.threads.find((t) => t.id === id);
      const current = currentSession();
      if (!thread || !title || title === thread.title) return;
      dispatch({ type: "renamed", threadId: id, title });
      if (!thread.serverId || !current) return;
      api.renameConversation(current.token, thread.serverId, title).catch((err) => {
        dispatch({ type: "renamed", threadId: id, title: thread.title });
        undo.notify(`The conversation could not be renamed. ${describeError(err)}`);
      });
    },
    [currentSession, dispatch, undo],
  );

  const deleteThread = useCallback(
    (id: string) => {
      const thread = latest.current.threads.find((t) => t.id === id);
      if (!thread) return;
      for (const turn of thread.turns) runs.get(turn.id)?.abort();
      const wasOpen = latest.current.activeId === id;
      dispatch({ type: "hidden", threadId: id, hidden: true });
      undo.offer({
        text: `Deleted “${thread.title}”.`,
        restore: () => {
          dispatch({ type: "hidden", threadId: id, hidden: false });
          if (wasOpen && latest.current.activeId === null) show(id);
        },
        commit: (closing) => {
          const current = currentSession();
          const serverId = latest.current.threads.find((t) => t.id === id)?.serverId;
          if (!serverId || !current) return dispatch({ type: "removed", threadId: id });
          // It stays hidden instead of removed: a list from before may still be under way.
          api.deleteConversation(current.token, serverId, closing).catch((err) => {
            if (hasCode(err, "not_found")) return;
            dispatch({ type: "hidden", threadId: id, hidden: false });
            undo.notify(`“${thread.title}” could not be deleted. ${describeError(err)}`);
          });
        },
      });
    },
    [currentSession, dispatch, runs, show, undo],
  );

  // --- runs ---------------------------------------------------------------------------------
  const execute = useCallback(
    async (threadId: string, turn: Turn) => {
      const controller = new AbortController();
      const { signal } = controller;
      runs.set(turn.id, controller);
      const ids = { threadId, turnId: turn.id };

      const send = async (sessionToken: string | null) => {
        const thread = latest.current.threads.find((t) => t.id === threadId);
        const body = {
          scope: turn.scope,
          conversation_id: sessionToken ? (thread?.serverId ?? null) : null,
          history: turn.sentAs ? [] : historyFor(thread, turn.id),
        };
        const question = turn.sentAs ?? turn.question;
        const onProgress = (event: Turn["events"][number]) => dispatch({ type: "progress", ...ids, event });
        const options = { token: sessionToken, signal, onProgress };
        if (turn.mode === "search") {
          return { search: await api.search({ query: question, scope: turn.scope }, sessionToken, signal) };
        }
        if (turn.mode === "agent") {
          const approvals = { approved_tools: turn.approvedTools, approved_steps: turn.approvedSteps };
          const raw = await api.agent({ ...body, task: question, ...approvals }, options);
          return { agent: completeAgent(raw) };
        }
        const raw = await api.query({ ...body, query: question, use_cache: !turn.live }, options);
        return { query: completeQuery(raw) };
      };

      const attempt = async () => {
        const used = currentSession()?.token ?? null;
        try {
          return await send(used);
        } catch (err) {
          if (used && hasCode(err, "session_required")) {
            rejectSession(used);
            // The sample documents need no session: an ended one must not block them.
            if (turn.scope === "samples") return await send(null);
          }
          if (hasCode(err, "not_found")) {
            dispatch({ type: "detached", threadId }); // deleted in another tab: go on without it
            return await send(used);
          }
          throw err;
        }
      };

      try {
        await monitor.whenOnline(signal);
        dispatch({ type: "started", ...ids });
        const result = await attempt();
        const done: { conversation_id: string | null } | undefined = result.query ?? result.agent;
        const before = latest.current.threads.find((t) => t.id === threadId);
        dispatch({
          type: "finished",
          ...ids,
          result,
          serverId: done?.conversation_id ?? null,
          at: new Date().toISOString(),
        });
        const thread = latest.current.threads.find((t) => t.id === threadId);
        const ended = thread?.turns.find((t) => t.id === turn.id);
        const answer = ended && answerOf(ended);
        announce(
          result.search
            ? `${result.search.chunks.length} passages found.`
            : answer
              ? `Answer ready. ${checkText(answer)}.`
              : result.agent?.status === "awaiting_approval"
                ? "The agent is waiting for approval."
                : "The run ended without an answer.",
        );
        if (done?.conversation_id) {
          const current = currentSession();
          if (thread?.renamed && !before?.serverId && current) {
            await api.renameConversation(current.token, done.conversation_id, thread.title).catch(() => undefined);
          }
          void syncThreads();
        }
      } catch (err) {
        if (err instanceof StoppedError) {
          dispatch({ type: "stopped", ...ids });
          announce("Stopped.");
        } else {
          if (isConnectionError(err)) monitor.check();
          const message = describeError(err);
          dispatch({ type: "failed", ...ids, error: { code: err instanceof ApiError ? err.code : "error", message } });
          announce(message);
        }
      } finally {
        runs.delete(turn.id);
        void refreshDemo();
      }
    },
    [currentSession, dispatch, refreshDemo, rejectSession, runs, syncThreads],
  );

  const ask = useCallback(
    (input: Ask) => {
      const thread = latest.current.threads.find((t) => t.id === latest.current.activeId);
      const question = input.question.trim();
      if (!question || isRunning(thread?.turns.at(-1)) || (thread && !thread.loaded)) return;
      const threadId = thread?.id ?? newId();
      const turn = newTurn(newId(), { ...input, question }, new Date().toISOString());
      dispatch({ type: "ask", threadId, turn });
      setScope(shownScope.current); // asked in spite of the note that the documents are gone
      showLatest();
      announce(input.mode === "agent" ? "The agent is running." : input.mode === "search" ? "Searching." : "Answering.");
      void execute(threadId, turn);
    },
    [dispatch, execute, showLatest],
  );

  const retry = useCallback(
    (turn: Turn) => {
      const { question, mode: ownMode, scope: ownScope, sentAs, approvedTools, approvedSteps } = turn;
      const own = { question, mode: ownMode, scope: ownScope, sentAs, approvedTools, approvedSteps };
      const thread = latest.current.threads.find((t) => t.turns.some((x) => x.id === turn.id));
      if (!thread || isRunning(thread.turns.at(-1))) return;
      // A stopped or failed run has nothing worth keeping, and nothing was saved: it starts
      // again in its place, unless the conversation went on after it.
      if ((turn.state === "stopped" || turn.state === "failed") && thread.turns.at(-1)?.id === turn.id) {
        const again = newTurn(turn.id, { ...own, live: turn.live }, new Date().toISOString());
        dispatch({ type: "restart", threadId: thread.id, turn: again });
        void execute(thread.id, again);
      } else {
        ask({ ...own, live: true });
      }
    },
    [ask, dispatch, execute],
  );

  const stop = useCallback((turnId: string) => runs.get(turnId)?.abort(), [runs]);

  // --- documents ------------------------------------------------------------------------------
  const loadDocuments = useCallback(async () => {
    const current = currentSession();
    if (!current) return;
    const isNewest = lists.documents();
    try {
      const list = await api.documents(current.token);
      if (currentSession()?.token !== current.token || !isNewest()) return;
      setAllDocuments(list);
      setDocumentsError(null);
    } catch (err) {
      if (hasCode(err, "session_required")) rejectSession(current.token);
      else setDocumentsError(describeError(err));
    }
  }, [currentSession, lists, rejectSession]);

  const services = useRef({ loadDocuments, rejectSession, currentSession, startSession, undo, perMinute: 6 });
  services.current = {
    loadDocuments,
    rejectSession,
    currentSession,
    startSession,
    undo,
    perMinute: demo?.limits.rate_limit_per_minute ?? 6,
  };
  const awaited = useRef(new Set<string>()).current; // stored from this page, not yet known to be ready
  const [uploads] = useState(() => {
    const store = async (file: File, signal: AbortSignal) => {
      const current = services.current.currentSession() ?? (await services.current.startSession());
      try {
        return await api.upload(current.token, file, signal);
      } catch (err) {
        // Not on to a new session: the old one may be gone because everything was deleted in another
        // tab. The person hears that it has ended, and can send the file again.
        if (hasCode(err, "session_required")) services.current.rejectSession(current.token);
        throw err;
      }
    };
    return new UploadQueue({
      send: async (file, signal) => {
        await monitor.whenOnline(signal);
        await deletion.answered; // the same file may have been deleted just now, to add it again
        const stored = await store(file, signal);
        if (!stored.duplicate || !deletion.sent.has(stored.document.id)) return stored;
        await deletion.answered; // it was found just before its deletion arrived
        return store(file, signal);
      },
      onStored: ({ document, duplicate }) => {
        if (!duplicate) awaited.add(document.id);
        else if (deletion.pending === document.id) services.current.undo.restore(); // added again: it stays
        void services.current.loadDocuments();
      },
      describe: describeError,
      // Browsers hide Retry-After from pages of another origin unless the server allows it.
      waitFor: (err) =>
        hasCode(err, "rate_limited")
          ? ((err as ApiError).retryAfter ?? Math.ceil(60 / services.current.perMinute) + 1)
          : null,
    });
  });

  const addFiles = useCallback(
    (files: File[]) => uploads.add(files, { maxBytes: sessionLimits?.upload_max_bytes ?? 1_000_000 }),
    [uploads, sessionLimits],
  );

  const pending = allDocuments?.some((d) => d.status === "queued" || d.status === "processing") ?? false;
  useEffect(() => (pending ? repeat(loadDocuments, 1500) : undefined), [pending, loadDocuments]);

  // Someone who adds a document wants to ask about it: search the documents once one is ready.
  useEffect(() => {
    const added = allDocuments?.filter((doc) => doc.status === "ready" && awaited.has(doc.id)) ?? [];
    if (added.length === 0) return;
    for (const doc of added) awaited.delete(doc.id);
    setScope((now) => (now === "samples" ? "session" : now));
    const names = added.map((doc) => doc.filename).join(", ");
    announce(`${names} ${added.length === 1 ? "is" : "are"} ready. Questions now search your documents.`);
  }, [allDocuments, awaited]);

  const deleteDocument = useCallback(
    (doc: DocumentRecord) => {
      const hide = (hidden: boolean) =>
        setHiddenDocuments((now) => {
          const next = new Set(now);
          if (hidden) next.add(doc.id);
          else next.delete(doc.id);
          return next;
        });
      hide(true);
      undo.offer({
        text: `Deleted “${doc.filename}”.`,
        restore: () => {
          deletion.pending = null;
          hide(false);
        },
        commit: (closing) => {
          deletion.pending = null;
          const current = currentSession();
          if (!current) return;
          deletion.sent.add(doc.id);
          const answer = api
            .deleteDocument(current.token, doc.id, closing)
            .then(() => void loadDocuments())
            .catch((err) => {
              if (hasCode(err, "not_found")) return void loadDocuments();
              deletion.sent.delete(doc.id);
              hide(false);
              undo.notify(`“${doc.filename}” could not be deleted. ${describeError(err)}`);
            });
          deletion.answered = Promise.all([deletion.answered, answer]);
        },
      });
      deletion.pending = doc.id; // after the offer, which carries out the one before
    },
    [currentSession, deletion, loadDocuments, undo],
  );

  const deleteEverything = useCallback(async () => {
    for (const controller of runs.values()) controller.abort();
    uploads.clear();
    undo.hold(true); // if this fails, a deletion from just before can still be undone or carried out
    try {
      await deleteSession();
    } catch (err) {
      undo.hold(false);
      throw err;
    }
    undo.forget();
    dispatch({ type: "cleared" });
    setScope("samples");
    showLatest();
    announce("Your documents and conversations were deleted.");
  }, [deleteSession, dispatch, runs, showLatest, undo, uploads]);

  // --- the session and the server come and go ---------------------------------------------------
  const previous = useRef<string | null>(null);
  useEffect(() => {
    if (previous.current !== token) {
      if (previous.current) {
        dispatch({ type: "sessionEnded" });
        uploads.interrupt(describeError(new ApiError(401, "session_required", "")));
      }
      previous.current = token;
      setAllDocuments(null);
      setDocumentsError(null);
      setHiddenDocuments(new Set());
    }
    if (!token || connection !== "online") return;
    void loadDocuments();
    void syncThreads();
  }, [token, connection, dispatch, loadDocuments, syncThreads, uploads]);

  useEffect(() => {
    if (connection !== "online" || samples) return;
    api
      .samples()
      .then((list) => setSamples(list.map((sample) => sample.name)))
      .catch(() => undefined); // an older server: the page does without the list
  }, [connection, samples]);

  // /?mode=agent is where the former /agent page leads.
  useEffect(() => {
    const query = new URLSearchParams(window.location.search);
    if (query.get("mode") === "agent") setMode("agent");
  }, []);

  const active = state.threads.find((thread) => thread.id === state.activeId) ?? null;

  const value: WorkspaceState = {
    threads: state.threads,
    active,
    opening,
    openThread,
    renameThread,
    deleteThread,
    draft,
    setDraft,
    mode,
    setMode,
    scope,
    setScope,
    documentsGone: scope !== wantedScope,
    ask,
    retry,
    stop,
    documents,
    hasDocuments,
    documentsError,
    uploads,
    addFiles,
    deleteDocument,
    samples,
    deleteEverything,
    inspector,
    undo,
    announcement,
    announce,
  };
  return <WorkspaceContext.Provider value={value}>{children}</WorkspaceContext.Provider>;
}
