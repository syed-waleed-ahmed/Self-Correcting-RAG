import assert from "node:assert/strict";
import { test } from "node:test";
import { ConnectionMonitor } from "./connection.ts";
import { StoppedError } from "./errors.ts";

const quick = { patienceMs: 5, retryMs: 1, giveUpMs: 20, slowRetryMs: 5, freshMs: 1000 };
const until = async (condition: () => boolean) => {
  for (let i = 0; i < 400 && !condition(); i++) await new Promise((resolve) => setTimeout(resolve, 2));
  assert.ok(condition());
};

test("a server that sleeps is waking, then unreachable, and still found when it is back", async () => {
  let up = false;
  const seen: string[] = [];
  const monitor = new ConnectionMonitor(async () => {
    if (!up) throw new Error("down");
  }, quick);
  monitor.subscribe(() => seen.push(monitor.get()));
  monitor.check();
  await until(() => monitor.get() === "unreachable");
  up = true;
  await until(() => monitor.get() === "online");
  assert.deepEqual(seen, ["waking", "unreachable", "online"]);
});

test("a slow first answer counts as waking before it fails", async () => {
  let answer = () => {};
  const monitor = new ConnectionMonitor(() => new Promise<void>((resolve) => (answer = resolve)), quick);
  monitor.check();
  assert.equal(monitor.get(), "connecting");
  await until(() => monitor.get() === "waking");
  answer();
  await until(() => monitor.get() === "online");
});

test("a question waits for the server, and can be stopped while it waits", async () => {
  let up = false;
  const monitor = new ConnectionMonitor(async () => {
    if (!up) throw new Error("down");
  }, quick);
  const stop = new AbortController();
  const stopped = monitor.whenOnline(stop.signal);
  const waiting = monitor.whenOnline();
  stop.abort();
  await assert.rejects(stopped, StoppedError);
  up = true;
  await waiting;
  assert.equal(monitor.get(), "online");
});

test("an awake server is asked again only after a long silence", async () => {
  let probes = 0;
  const health = async () => void (probes += 1);
  const fresh = new ConnectionMonitor(health, quick);
  await fresh.whenOnline();
  await fresh.whenOnline();
  assert.equal(probes, 1);
  const stale = new ConnectionMonitor(health, { ...quick, freshMs: -1 });
  await stale.whenOnline();
  await stale.whenOnline();
  assert.equal(probes, 3);
});

test("a device without a network is offline, not a sleeping server", async () => {
  let network = false;
  const monitor = new ConnectionMonitor(async () => {}, quick, () => network);
  monitor.check();
  await until(() => monitor.get() === "offline");
  network = true;
  monitor.check();
  await until(() => monitor.get() === "online");
});
