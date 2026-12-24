import assert from "node:assert/strict";
import { test } from "node:test";
import { markdownBlocks } from "./markdown.ts";

test("a list right after its lead-in line is still a list", () => {
  assert.deepEqual(markdownBlocks("It returns:\n* The answer\n* The evaluation score"), [
    { kind: "paragraph", text: "It returns:" },
    { kind: "bullets", items: ["The answer", "The evaluation score"] },
  ]);
});

test("paragraphs keep their line breaks and lists end where prose resumes", () => {
  assert.deepEqual(
    markdownBlocks("**Trigger:**\nA score below 0.7.\n\n1. Retrieve\n2) Grade\nThen it returns."),
    [
      { kind: "paragraph", text: "**Trigger:**\nA score below 0.7." },
      { kind: "numbers", start: 1, items: ["Retrieve", "Grade"] },
      { kind: "paragraph", text: "Then it returns." },
    ],
  );
});

test("headings stand alone and blank lines inside a list do not split it", () => {
  assert.deepEqual(markdownBlocks("## Result\nThree documents:\n\n- a.md\n\n- b.md"), [
    { kind: "heading", text: "Result" },
    { kind: "paragraph", text: "Three documents:" },
    { kind: "bullets", items: ["a.md", "b.md"] },
  ]);
});

test("a numbered list goes on counting after the bullets under an item", () => {
  assert.deepEqual(markdownBlocks("1. Retrieve\n   - dense\n   - BM25\n2. Grade\n3. Answer"), [
    { kind: "numbers", start: 1, items: ["Retrieve"] },
    { kind: "bullets", items: ["dense", "BM25"] },
    { kind: "numbers", start: 2, items: ["Grade", "Answer"] },
  ]);
});

test("empty input gives no blocks", () => {
  assert.deepEqual(markdownBlocks("  \n\n "), []);
});
