// The visitor's anonymous session, kept in this browser only.
//
// The token is a bearer secret for a 24-hour anonymous session that holds no
// account data. localStorage can come back empty or throw (private windows,
// blocked storage), so every access is guarded and the app works without it.

export interface StoredSession {
  token: string;
  sessionId: string;
  expiresAt: string;
}

export const SESSION_KEY = "scrag.session.v1";

type StorageLike = Pick<Storage, "getItem" | "setItem" | "removeItem">;

function defaultStorage(): StorageLike | null {
  try {
    return typeof window === "undefined" ? null : window.localStorage;
  } catch {
    return null;
  }
}

export function loadSession(
  storage: StorageLike | null = defaultStorage(),
  now: Date = new Date(),
): StoredSession | null {
  try {
    const raw = storage?.getItem(SESSION_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<StoredSession>;
    const expires = new Date(parsed.expiresAt ?? "");
    if (!parsed.token || !parsed.sessionId || Number.isNaN(expires.getTime()) || expires <= now) {
      storage?.removeItem(SESSION_KEY);
      return null;
    }
    return { token: parsed.token, sessionId: parsed.sessionId, expiresAt: parsed.expiresAt! };
  } catch {
    return null;
  }
}

export function saveSession(session: StoredSession, storage: StorageLike | null = defaultStorage()): void {
  try {
    storage?.setItem(SESSION_KEY, JSON.stringify(session));
  } catch {
    /* storage unavailable: the session lasts until the page is closed */
  }
}

/**
 * Forgets the session with this token, and only that one: another tab may have started a
 * newer session since. Returns the session that is stored now, if there is one.
 */
export function clearSession(token: string, storage: StorageLike | null = defaultStorage()): StoredSession | null {
  const stored = loadSession(storage);
  if (stored && stored.token !== token) return stored;
  try {
    storage?.removeItem(SESSION_KEY);
  } catch {
    /* nothing to clear */
  }
  return null;
}
