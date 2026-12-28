import assert from "node:assert/strict";
import { test } from "node:test";
import { answerOf } from "./answers.ts";
import { answerForClipboard, markdownFilename, turnToMarkdown } from "./exporting.ts";
import { completeQuery } from "./responses.ts";
import { newTurn } from "./threads.ts";
import type { Attempt } from "./types.ts";

const turn = {
  ...newTurn("t", { question: "What is k1?", mode: "auto", scope: "samples" }, "2026-12-01T00:00:00Z"),
  query: completeQuery({
    answer: "Saturation [1].",
    evaluation_status: "below_threshold",
    best_attempt: 1,
    attempt_history: [
      {
        number: 1,
        judge_model: "judge",
        claims: [
          { text: "Saturation", supported: true, documents: [1] },
          { text: "Made up", supported: false, documents: [] },
        ],
      } as unknown as Attempt,
    ],
    used_chunks: [
      { source: "bm25.md", text: "k1 is\nsaturation", score: 1, fusion_score: null, keyword_score: null, guardrail_score: null },
      { source: "other.md", text: "more", score: 1, fusion_score: null, keyword_score: null, guardrail_score: null },
    ],
  }),
};

test("a copied answer says what its numbers stand for", () => {
  assert.equal(answerForClipboard(answerOf(turn)!), "Saturation [1].\n\n[1] bm25.md");
});

test("an exported answer keeps its check and its passages", () => {
  const text = turnToMarkdown(turn);
  for (const part of [
    "## What is k1?",
    "Saturation [1].",
    "1 of 2 claims supported",
    "- Made up",
    "[1] bm25.md\n\n> k1 is\n> saturation",
  ]) {
    assert.ok(text.includes(part), part);
  }
});

test("file names come from titles", () => {
  assert.equal(markdownFilename("What is BM25?"), "what-is-bm25.md");
  assert.equal(markdownFilename("???"), "answer.md");
});
