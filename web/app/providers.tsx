"use client";

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
  type ReactNode,
} from "react";
import { WorkspaceProvider } from "@/components/workspace-state";
import { api, connection as monitor } from "@/lib/api";
import type { Connection } from "@/lib/connection";
import { hasCode } from "@/lib/errors";
import { SESSION_KEY, clearSession, loadSession, saveSession, type StoredSession } from "@/lib/session";
import type { DemoInfo } from "@/lib/types";

interface AppState {
  connection: Connection;
  demo: DemoInfo | null;
  refreshDemo: () => Promise<void>;
  /** The visitor's anonymous session (null: none yet). `sessionLoaded` is false until read from storage. */
  session: StoredSession | null;
  sessionLoaded: boolean;
  sessionLimits: Record<string, number> | null;
  /** The session as it is right now, for work that started before it changed. */
  currentSession: () => StoredSession | null;
  startSession: () => Promise<StoredSession>;
  /** Delete the session and everything in it on the server, then forget it. */
  deleteSession: () => Promise<void>;
  /** The server no longer knows this token: forget it, but not a newer one of another tab. */
  rejectSession: (token: string) => void;
}

const AppContext = createContext<AppState | null>(null);

export function useApp(): AppState {
  const state = useContext(AppContext);
  if (!state) throw new Error("useApp must be used inside <Providers>");
  return state;
}

export function Providers({ children }: { children: ReactNode }) {
  const connection = useSyncExternalStore(monitor.subscribe, monitor.get, () => "connecting" as const);
  const [demo, setDemo] = useState<DemoInfo | null>(null);
  const [session, setSessionState] = useState<StoredSession | null>(null);
  const [sessionLoaded, setSessionLoaded] = useState(false);
  const [sessionLimits, setSessionLimits] = useState<Record<string, number> | null>(null);
  const sessionRef = useRef<StoredSession | null>(null);
  const starting = useRef<Promise<StoredSession> | null>(null);

  const setSession = useCallback((next: StoredSession | null) => {
    if (next?.token === sessionRef.current?.token) return;
    sessionRef.current = next;
    setSessionState(next);
    setSessionLimits(null);
  }, []);

  const refreshDemo = useCallback(async () => {
    try {
      setDemo(await api.demo());
    } catch {
      /* keep the last known info */
    }
  }, []);

  useEffect(() => {
    monitor.check();
    window.addEventListener("online", monitor.check);
    window.addEventListener("offline", monitor.check);
    return () => {
      window.removeEventListener("online", monitor.check);
      window.removeEventListener("offline", monitor.check);
    };
  }, []);

  useEffect(() => {
    if (connection === "online") void refreshDemo();
  }, [connection, refreshDemo]);

  // The session lives in this browser only. Read it after mount (no SSR mismatch), and again
  // whenever another tab starts or deletes one.
  useEffect(() => {
    const read = () => setSession(loadSession());
    const onStorage = (event: StorageEvent) => {
      if (event.key === SESSION_KEY || event.key === null) read();
    };
    read();
    setSessionLoaded(true);
    window.addEventListener("storage", onStorage);
    return () => window.removeEventListener("storage", onStorage);
  }, [setSession]);

  const startSession = useCallback(() => {
    starting.current ??= (async () => {
      try {
        const created = await api.createSession();
        const other = loadSession();
        if (other) {
          // Another tab was faster. Only one can be kept, and nobody could delete what is in the other.
          void api.deleteSession(created.token).catch(() => undefined);
          setSession(other);
          return other;
        }
        const stored = { token: created.token, sessionId: created.session_id, expiresAt: created.expires_at };
        saveSession(stored);
        setSession(stored);
        setSessionLimits(created.limits);
        return stored;
      } finally {
        starting.current = null;
      }
    })();
    return starting.current;
  }, [setSession]);

  const rejectSession = useCallback(
    (token: string) => {
      const stored = clearSession(token);
      if (sessionRef.current?.token === token) setSession(stored);
    },
    [setSession],
  );

  const deleteSession = useCallback(async () => {
    const token = sessionRef.current?.token;
    if (!token) return;
    try {
      await api.deleteSession(token);
    } catch (err) {
      if (!hasCode(err, "session_required")) throw err; // it had expired already
    }
    rejectSession(token);
  }, [rejectSession]);

  // Learn the session's limits, and whether the server still knows it. Drop it when its time is up.
  useEffect(() => {
    if (!session) return;
    const left = new Date(session.expiresAt).getTime() - Date.now();
    const expiry = setTimeout(() => rejectSession(session.token), Math.min(Math.max(left, 0), 2 ** 31 - 1));
    if (connection === "online" && !sessionLimits) {
      api
        .session(session.token)
        .then((info) => sessionRef.current?.token === session.token && setSessionLimits(info.limits))
        .catch((err) => hasCode(err, "session_required") && rejectSession(session.token));
    }
    return () => clearTimeout(expiry);
  }, [session, sessionLimits, connection, rejectSession]);

  const currentSession = useCallback(() => sessionRef.current, []);

  const value = useMemo<AppState>(
    () => ({
      connection,
      demo,
      refreshDemo,
      session,
      sessionLoaded,
      sessionLimits,
      currentSession,
      startSession,
      deleteSession,
      rejectSession,
    }),
    [
      connection,
      demo,
      refreshDemo,
      session,
      sessionLoaded,
      sessionLimits,
      currentSession,
      startSession,
      deleteSession,
      rejectSession,
    ],
  );
  return (
    <AppContext.Provider value={value}>
      <WorkspaceProvider>{children}</WorkspaceProvider>
    </AppContext.Provider>
  );
}
