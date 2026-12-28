import assert from "node:assert/strict";
import { test } from "node:test";
import { ApiError, describeError, hasCode } from "./errors.ts";
import type { DocumentUpload } from "./types.ts";
import { UploadQueue, fileProblem } from "./uploads.ts";

const file = (name: string) => new File(["text"], name);
const stored = (name: string, duplicate = false) =>
  ({ document: { id: name, filename: duplicate ? "first.txt" : name }, job_id: null, duplicate }) as DocumentUpload;

function queue(send: (file: File, signal: AbortSignal) => Promise<DocumentUpload>) {
  const log: string[] = [];
  const uploads = new UploadQueue({
    send,
    onStored: (upload) => log.push(upload.document.id),
    describe: describeError,
    waitFor: (err) => (hasCode(err, "rate_limited") ? ((err as ApiError).retryAfter ?? 10) : null),
    sleep: async (seconds) => void log.push(`wait ${seconds}`),
  });
  const idle = async () => {
    for (let i = 0; i < 200; i++) await Promise.resolve();
    await new Promise((resolve) => setTimeout(resolve, 5));
  };
  return { uploads, log, idle };
}

test("five files go up one after another, and a rate limit only makes them wait", async () => {
  let active = 0;
  let most = 0;
  let calls = 0;
  const { uploads, log, idle } = queue(async (f) => {
    active += 1;
    most = Math.max(most, active);
    await Promise.resolve();
    active -= 1;
    calls += 1;
    if (calls === 4) throw new ApiError(429, "rate_limited", "", null, 10);
    return stored(f.name);
  });
  uploads.add(["1.txt", "2.txt", "3.txt", "4.txt", "5.txt"].map(file), { maxBytes: 100 });
  await idle();
  assert.deepEqual(log, ["1.txt", "2.txt", "3.txt", "wait 10", "4.txt", "5.txt"]);
  assert.equal(most, 1);
  assert.deepEqual(uploads.get(), []);
});

test("every file keeps its own error, and the good ones still go up", async () => {
  const { uploads, log, idle } = queue(async (f) => {
    if (f.name === "broken.pdf") throw new ApiError(422, "unreadable_document", "It could not be read.");
    return stored(f.name, f.name === "copy.txt");
  });
  uploads.add(["photo.png", "broken.pdf", "copy.txt", "good.txt"].map(file), { maxBytes: 100 });
  await idle();
  assert.deepEqual(
    uploads.get().map((item) => [item.name, item.state, item.message, item.retryable]),
    [
      ["photo.png", "failed", "This type of file is not supported.", false],
      ["broken.pdf", "failed", "It could not be read.", false],
      ["copy.txt", "duplicate", "Same text as first.txt, which is kept.", false],
    ],
  );
  assert.deepEqual(log, ["copy.txt", "good.txt"]);
});

test("clearing stops the running upload, sends none of the rest, and leaves the queue usable", async () => {
  const sent: string[] = [];
  const { uploads, log, idle } = queue((f, signal) => {
    sent.push(f.name);
    if (f.name !== "slow.txt") return Promise.resolve(stored(f.name));
    return new Promise((_, reject) => signal.addEventListener("abort", () => reject(new Error("stopped"))));
  });
  uploads.add(["slow.txt", "next.txt"].map(file), { maxBytes: 100 });
  await idle();
  uploads.clear();
  await idle();
  assert.deepEqual(sent, ["slow.txt"]);
  assert.deepEqual(uploads.get(), []);
  uploads.add([file("later.txt")], { maxBytes: 100 });
  await idle();
  assert.deepEqual(log, ["later.txt"]);
});

test("files of a session that is gone wait for a retry, also the one that waits for the rate limit", async () => {
  const sent: string[] = [];
  let wake = () => {};
  const uploads = new UploadQueue({
    send: async (f) => {
      sent.push(f.name);
      if (sent.length === 1) throw new ApiError(429, "rate_limited", "", null, 10);
      return stored(f.name);
    },
    onStored: () => {},
    describe: describeError,
    waitFor: (err) => (hasCode(err, "rate_limited") ? 10 : null),
    sleep: () => new Promise((resolve) => (wake = resolve)),
  });
  const idle = () => new Promise((resolve) => setTimeout(resolve, 5));
  uploads.add(["1.txt", "2.txt"].map(file), { maxBytes: 100 });
  await idle();
  uploads.interrupt("It is gone.");
  wake();
  await idle();
  assert.deepEqual(sent, ["1.txt"]);
  assert.deepEqual(uploads.get().map((i) => [i.state, i.message, i.retryable]), Array(2).fill(["failed", "It is gone.", true]));
  uploads.retry(uploads.get()[1]!.id);
  await idle();
  assert.deepEqual(sent, ["1.txt", "2.txt"]);
});

test("a full session fails the rest at once, and a retry starts again", async () => {
  let full = true;
  let calls = 0;
  const { uploads, log, idle } = queue(async (f) => {
    calls += 1;
    if (full) throw new ApiError(409, "session_quota_exceeded", "Full.");
    return stored(f.name);
  });
  uploads.add([file("a.txt"), file("b.txt")], { maxBytes: 100 });
  await idle();
  assert.equal(calls, 1);
  assert.deepEqual(uploads.get().map((item) => item.message), ["Full.", "Full."]);
  full = false;
  uploads.retry(uploads.get()[1]!.id);
  await idle();
  assert.deepEqual(log, ["b.txt"]);
  uploads.dismiss(uploads.get()[0]!.id);
  assert.deepEqual(uploads.get(), []);
});

for (const code of ["client_session_quota_exceeded", "client_upload_quota_exceeded"]) {
  test(`${code} ends the batch: one request, no waiting, no offer to retry`, async () => {
    let calls = 0;
    const { uploads, log, idle } = queue(async () => {
      calls += 1;
      throw new ApiError(429, code, "From the server.", null, 40_000);
    });
    uploads.add(["1.txt", "2.txt", "3.txt"].map(file), { maxBytes: 100 });
    await idle();
    assert.equal(calls, 1);
    assert.deepEqual(log, []);
    for (const item of uploads.get()) {
      assert.deepEqual([item.state, item.retryable], ["failed", false]);
      assert.match(item.message!, /midnight UTC/);
    }
  });
}

test("a private server refuses the batch once, says why and offers no retry", async () => {
  let calls = 0;
  const { uploads, idle } = queue(async () => {
    calls += 1;
    throw new ApiError(401, "unauthorized", "Invalid or missing API token.", "545417ee-0000");
  });
  uploads.add(["1.txt", "2.txt"].map(file), { maxBytes: 100 });
  await idle();
  assert.equal(calls, 1);
  for (const item of uploads.get()) {
    assert.deepEqual([item.state, item.retryable], ["failed", false]);
    assert.match(item.message!, /^This server is private/);
  }
});

test("problems that need no request", () => {
  assert.equal(fileProblem({ name: "a.TXT", size: 10 }, { maxBytes: 100 }), null);
  assert.equal(fileProblem({ name: "a.txt", size: 0 }, { maxBytes: 100 }), "The file is empty.");
  assert.equal(fileProblem({ name: "a.txt", size: 2_000_000 }, { maxBytes: 1_000_000 }), "It is 2 MB; the limit is 1 MB.");
  assert.equal(fileProblem({ name: "README", size: 1 }, { maxBytes: 100 }), "This type of file is not supported.");
});
