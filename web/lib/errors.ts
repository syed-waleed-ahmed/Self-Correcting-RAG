// What a failed request means for the person who made it: what happened, and what to do.

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly requestId: string | null;
  readonly retryAfter: number | null;

  constructor(
    status: number,
    code: string,
    message: string,
    requestId: string | null = null,
    retryAfter: number | null = null,
  ) {
    super(message);
    this.status = status;
    this.code = code;
    this.requestId = requestId;
    this.retryAfter = retryAfter;
  }
}

/** The person stopped the request; nothing went wrong. */
export class StoppedError extends Error {}

export function hasCode(err: unknown, ...codes: string[]): boolean {
  return err instanceof ApiError && codes.includes(err.code);
}

/** The server could not be reached, or stopped talking. */
export function isConnectionError(err: unknown): boolean {
  return hasCode(err, "network_error", "stream_silent", "stream_interrupted", "stream_incomplete");
}

/** "40 s", "3 min" or "5 h", rounded up: waiting that long is enough. */
export function wait(seconds: number): string {
  if (seconds < 90) return `${Math.max(1, Math.ceil(seconds))} s`;
  if (seconds < 5400) return `${Math.ceil(seconds / 60)} min`;
  return `${Math.ceil(seconds / 3600)} h`;
}

const TEXT: Record<string, string> = {
  network_error: "The server could not be reached. Check your connection and try again.",
  offline: "You are offline. Try again when you are connected.",
  unauthorized:
    "This server is private: it answers only to its operator's key, which this page can't send. Use the API instead.",
  stream_silent: "The server went silent for 45 seconds, so the run was given up. Try again.",
  stream_interrupted: "The connection broke off before the answer was complete. Try again.",
  stream_incomplete: "The server ended the run without an answer. Try again.",
  session_required:
    "Your private session has ended, and its documents and conversations with it. Add your files again to ask about them.",
  query_too_long: "The question is too long for this server. Shorten it and send it again.",
  demo_budget_exhausted:
    "The demo's live runs for today are used up. Sample questions and Search only still work.",
  client_quota_exceeded:
    "Your live runs for today are used up. Sample questions and Search only still work.",
  client_session_quota_exceeded:
    "You started as many sessions as the demo allows in a day. Questions about the sample documents work without one; uploads work again after midnight UTC.",
  client_upload_quota_exceeded:
    "You uploaded as many documents as the demo allows in a day. The ones you have stay until your session ends; more can be added after midnight UTC.",
  not_found: "It is no longer on the server. It may have been deleted in another tab.",
};

/**
 * A short, human message for any failure. A second line, "Request 1a2b3c4d", lets the owner
 * find it in the server's log; <ErrorText> sets it apart. The known cases don't need it.
 */
export function describeError(err: unknown): string {
  if (!(err instanceof ApiError)) return "Something went wrong on this page. Try again.";
  if (err.code === "rate_limited") {
    return `Too many requests in a short time. Try again in ${wait(err.retryAfter ?? 20)}.`;
  }
  const known = TEXT[err.code];
  if (known) return known;
  const text = err.message.replace(/\s+/g, " ").trim();
  return err.requestId ? `${text}\nRequest ${err.requestId.slice(0, 8)}` : text;
}
