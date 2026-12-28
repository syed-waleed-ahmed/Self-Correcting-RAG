import assert from "node:assert/strict";
import { test } from "node:test";
import { inOrder, repeat } from "./tasks.ts";

test("an answer that arrives after a newer one is not used", () => {
  const next = inOrder();
  const [first, second, third] = [next(), next(), next()];
  assert.deepEqual([second(), first(), third()], [true, false, true]);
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
  while (runs < 2) await new Promise((resolve) => setTimeout(resolve, 5));
  await new Promise((resolve) => setTimeout(resolve, 60)); // long enough for a third one
  assert.deepEqual([most, runs], [1, 2]);
});
