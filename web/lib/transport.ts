// Requests to the API: JSON, and Server-Sent Events for the runs that take seconds.
import { ApiError, StoppedError } from "./errors.ts";
import { createSseParser } from "./sse.ts";

/** A stream without a single byte for this long is dead: the server pings every 15 s. */
export const SILENCE_MS = 45_000;

export interface RequestOptions {
  method?: string;
  body?: unknown;
  token?: string | null;
  timeoutMs?: number;
  signal?: AbortSignal;
  /** Survives the page being closed (small requests only). */
  keepalive?: boolean;
}

export interface StreamOptions<P> {
  token?: string | null;
  signal?: AbortSignal;
  onProgress: (event: P) => void;
  silenceMs?: number;
}

export interface Transport {
  json<T>(path: string, options?: RequestOptions): Promise<T>;
  stream<T, P>(path: string, body: unknown, options: StreamOptions<P>): Promise<T>;
}

/**
 * `onContact` is called after every answer of the server, whatever it says, so that the
 * app knows when it was last awake.
 */
export function createTransport(
  base: string,
  { onContact = () => {}, fetcher = (...args) => fetch(...args) }: { onContact?: () => void; fetcher?: typeof fetch } = {},
): Transport {
  const request = async (
    path: string,
    options: RequestOptions,
    signal: AbortSignal,
    accept?: string,
  ): Promise<Response> => {
    const form = options.body instanceof FormData;
    const headers: Record<string, string> = {};
    if (options.body !== undefined && !form) headers["content-type"] = "application/json";
    if (options.token) headers["x-session-token"] = options.token;
    if (accept) headers.accept = accept;
    const response = await fetcher(`${base}/api/v1${path}`, {
      method: options.method ?? (options.body === undefined ? "GET" : "POST"),
      headers,
      body: options.body === undefined ? undefined : form ? (options.body as FormData) : JSON.stringify(options.body),
      keepalive: options.keepalive,
      signal,
    });
    onContact();
    if (!response.ok) throw await errorFrom(response);
    return response;
  };

  return {
    async json<T>(path: string, options: RequestOptions = {}): Promise<T> {
      const deadline = createDeadline(options.timeoutMs ?? 60_000, options.signal);
      try {
        const response = await request(path, options, deadline.signal);
        return response.status === 204 ? (undefined as T) : ((await response.json()) as T);
      } catch (err) {
        if (err instanceof ApiError) throw err;
        if (options.signal?.aborted) throw new StoppedError();
        throw new ApiError(0, "network_error", "The server could not be reached.");
      } finally {
        deadline.clear();
      }
    },

    async stream<T, P>(path: string, body: unknown, options: StreamOptions<P>): Promise<T> {
      const silence = createDeadline(options.silenceMs ?? SILENCE_MS, options.signal);
      let requestId: string | null = null;
      let started = false;
      try {
        const response = await request(path, { body, token: options.token }, silence.signal, "text/event-stream");
        requestId = response.headers.get("x-request-id");
        started = true;
        silence.restart();
        return await readEvents<T, P>(response, options.onProgress, silence.restart);
      } catch (err) {
        if (options.signal?.aborted) throw new StoppedError();
        if (err instanceof ApiError) throw err;
        if (silence.expired()) throw new ApiError(0, "stream_silent", "The server went silent.", requestId);
        throw started
          ? new ApiError(0, "stream_interrupted", "The connection broke off.", requestId)
          : new ApiError(0, "network_error", "The server could not be reached.");
      } finally {
        silence.clear();
      }
    },
  };
}

async function readEvents<T, P>(response: Response, onProgress: (event: P) => void, onBytes: () => void): Promise<T> {
  const requestId = response.headers.get("x-request-id");
  const reader = response.body?.getReader();
  if (!reader) throw new ApiError(0, "stream_incomplete", "The server sent no answer.", requestId);
  const decoder = new TextDecoder();
  const parser = createSseParser();
  let result: { value: T } | null = null;
  const handle = (event: string, data: string) => {
    const payload = JSON.parse(data);
    if (event === "progress") onProgress(payload as P);
    else if (event === "result") result = { value: payload as T };
    else if (event === "error") {
      throw new ApiError(
        payload.status ?? 500,
        payload.error ?? "internal_error",
        payload.detail ?? "The request failed.",
        payload.request_id ?? requestId,
        payload.retry_after ?? null,
      );
    }
  };
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      onBytes();
      for (const event of parser.push(decoder.decode(value, { stream: true }))) handle(event.event, event.data);
    }
    for (const event of parser.flush()) handle(event.event, event.data);
  } catch (err) {
    void reader.cancel().catch(() => undefined);
    throw err;
  }
  if (!result) throw new ApiError(0, "stream_incomplete", "The run ended without an answer.", requestId);
  return (result as { value: T }).value;
}

/** An abort signal that fires after `ms`, or when `outer` does. `restart` starts the time again. */
function createDeadline(ms: number, outer?: AbortSignal) {
  const controller = new AbortController();
  let expired = false;
  let timer: ReturnType<typeof setTimeout>;
  const start = () => {
    timer = setTimeout(() => {
      expired = true;
      controller.abort();
    }, ms);
  };
  const forward = () => controller.abort();
  if (outer?.aborted) forward();
  outer?.addEventListener("abort", forward, { once: true });
  start();
  return {
    signal: controller.signal,
    expired: () => expired,
    restart: () => {
      clearTimeout(timer);
      start();
    },
    clear: () => {
      clearTimeout(timer);
      outer?.removeEventListener("abort", forward);
    },
  };
}

async function errorFrom(response: Response): Promise<ApiError> {
  let code = "http_error";
  let message = `The server refused the request (status ${response.status}).`;
  try {
    const body = await response.json();
    if (typeof body?.error === "string") code = body.error;
    if (typeof body?.detail === "string") message = body.detail;
    else if (Array.isArray(body?.detail)) message = "The server could not accept the request as it was sent.";
  } catch {
    /* not JSON, e.g. an error page of the host's proxy */
  }
  const retry = Number(response.headers.get("retry-after"));
  return new ApiError(
    response.status,
    code,
    message,
    response.headers.get("x-request-id"),
    Number.isFinite(retry) && retry > 0 ? retry : null,
  );
}
