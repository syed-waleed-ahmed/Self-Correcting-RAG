import assert from "node:assert/strict";
import { test } from "node:test";
import { diffWords } from "./diff.ts";

const join = (changes: ReturnType<typeof diffWords>, without: string) =>
  changes.filter((change) => change.kind !== without).map((change) => change.text).join("");

test("shows the words that went and came, and keeps both texts whole", () => {
  const before = "The fee is 500 EUR. It was founded in 1850.";
  const after = "The fee is 600 EUR for students.";
  const changes = diffWords(before, after);
  assert.equal(join(changes, "added").replace(/\s+/g, " ").trim(), before);
  assert.equal(join(changes, "removed").trim(), after);
  assert.deepEqual(changes[0], { kind: "same", text: "The fee is " });
});

test("a word in common between two changes doesn't cut the phrase in two", () => {
  const changes = diffWords("It uses k = 60, the value of the paper.", "It uses k = 60 [2]. That is the common one.");
  assert.deepEqual(changes, [
    { kind: "same", text: "It uses k = " },
    { kind: "removed", text: "60, the value of the paper." },
    { kind: "added", text: "60 [2]. That is the common one." },
  ]);
});

test("equal and empty texts", () => {
  assert.deepEqual(diffWords("same text", "same text"), [{ kind: "same", text: "same text" }]);
  assert.deepEqual(diffWords("", ""), []);
  assert.deepEqual(diffWords("", "new"), [{ kind: "added", text: "new" }]);
});

test("very long texts are shown whole instead of being compared", () => {
  const long = "word ".repeat(2_000);
  assert.deepEqual(diffWords(long, "short").map((change) => change.kind), ["removed", "added"]);
});
