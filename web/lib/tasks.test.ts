import assert from "node:assert/strict";
import { test } from "node:test";
import { latestOnly, repeat } from "./tasks.ts";

test("only the newest task is current, and none after a cancel", () => {
  const tasks = latestOnly();
  const first = tasks.start();
  assert.equal(first(), true);
  const second = tasks.start();
  assert.deepEqual([first(), second()], [false, true]);
  tasks.cancel();
  assert.equal(second(), false);
});

test("a task is repeated, also after a run that changed nothing, until it is stopped", async () => {
  let runs = 0;
  const stop = repeat(async () => {
    runs += 1;
  }, 5);
  while (runs < 3) await new Promise((resolve) => setTimeout(resolve, 5));
  stop();
  const seen = runs;
  await new Promise((resolve) => setTimeout(resolve, 40));
  assert.equal(runs, seen);
});

test("the next run waits for a slow one, and stopping during a run ends it", async () => {
  let running = 0;
  let most = 0;
  let runs = 0;
  const stop = repeat(async () => {
    running += 1;
    most = Math.max(most, running);
    await new Promise((resolve) => setTimeout(resolve, 20));
    running -= 1;
    runs += 1;
    if (runs === 2) stop();
  }, 1);
  await new Promise((resolve) => setTimeout(resolve, 150));
  assert.deepEqual([most, runs], [1, 2]);
});
