import assert from "node:assert/strict";
import { test } from "node:test";
import { ApiError, StoppedError } from "./errors.ts";
import { createTransport } from "./transport.ts";

const events = (...chunks: (string | number)[]) =>
  new ReadableStream<Uint8Array>({
    async start(controller) {
      for (const chunk of chunks) {
        if (typeof chunk === "number") await new Promise((resolve) => setTimeout(resolve, chunk));
        else controller.enqueue(new TextEncoder().encode(chunk));
      }
      controller.close();
    },
  });

/** A fetch that answers with `body` and, like the real one, breaks the body off when aborted. */
const server = (body: ReadableStream<Uint8Array>, init?: ResponseInit) =>
  (async (_url: unknown, options?: RequestInit) => {
    const { readable, writable } = new TransformStream<Uint8Array, Uint8Array>();
    void body.pipeTo(writable, { signal: options?.signal ?? undefined }).catch(() => undefined);
    return new Response(readable, init);
  }) as typeof fetch;

const code = (expected: string) => (err: unknown) => err instanceof ApiError && err.code === expected;
const ignore = { onProgress: () => {} };

test("a stream reports its progress and gives its result", async () => {
  const seen: unknown[] = [];
  const { stream } = createTransport("", {
    fetcher: server(events('event: progress\ndata: {"stage":"retrieve"}\n\nevent: re', 'sult\ndata: {"answer":"ok"}\n\n')),
  });
  const result = await stream("/query/stream", {}, { onProgress: (event) => seen.push(event) });
  assert.deepEqual([seen, result], [[{ stage: "retrieve" }], { answer: "ok" }]);
});

test("a stream that falls silent is given up; pings keep it alive", async () => {
  const dead = createTransport("", { fetcher: server(events(": ping\n\n", 200, "event: result\ndata: {}\n\n")) });
  await assert.rejects(dead.stream("/x", {}, { ...ignore, silenceMs: 30 }), code("stream_silent"));
  const slow = createTransport("", {
    fetcher: server(events(...Array(6).fill([20, ": ping\n\n"]).flat(), "event: result\ndata: 1\n\n")),
  });
  assert.equal(await slow.stream("/x", {}, { ...ignore, silenceMs: 60 }), 1);
});

test("stopping is not an error of the server", async () => {
  const stop = new AbortController();
  const { stream } = createTransport("", { fetcher: server(events(": ping\n\n", 200)) });
  const run = stream("/x", {}, { ...ignore, signal: stop.signal });
  setTimeout(() => stop.abort(), 10);
  await assert.rejects(run, StoppedError);
});

test("a stream that ends without a result, and one that ends with an error", async () => {
  const cut = createTransport("", { fetcher: server(events('event: progress\ndata: {"stage":"retrieve"}\n\n')) });
  await assert.rejects(cut.stream("/x", {}, ignore), code("stream_incomplete"));
  const failed = createTransport("", {
    fetcher: server(events('event: error\ndata: {"error":"llm_error","detail":"No.","status":502}\n\n')),
  });
  await assert.rejects(failed.stream("/x", {}, ignore), code("llm_error"));
});

test("HTTP errors keep the server's code, and every answer counts as contact", async () => {
  let contacts = 0;
  const { json } = createTransport("", {
    onContact: () => (contacts += 1),
    fetcher: async () =>
      Response.json({ error: "rate_limited", detail: "Slow down." }, { status: 429, headers: { "retry-after": "7" } }),
  });
  await assert.rejects(json("/x"), (err) => code("rate_limited")(err) && (err as ApiError).retryAfter === 7);
  assert.equal(contacts, 1);
  const down = createTransport("", { fetcher: () => Promise.reject(new TypeError("failed")) });
  await assert.rejects(down.json("/x"), code("network_error"));
});
