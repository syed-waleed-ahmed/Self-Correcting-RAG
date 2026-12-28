import assert from "node:assert/strict";
import { test } from "node:test";
import { answerOf, checkText, claimsText, isUncovered, verdictText } from "./answers.ts";
import { completeAgent, completeQuery } from "./responses.ts";
import { newTurn } from "./threads.ts";
import type { Attempt, QueryResponse } from "./types.ts";

const chunk = { source: "a.md", text: "x", score: 0.5, fusion_score: null, keyword_score: null, guardrail_score: 0.9 };
const attempt = (values: Partial<Attempt>) => ({ number: 1, answer: "", ...values }) as Attempt;

function answer(values: Partial<QueryResponse>) {
  const turn = newTurn("t", { question: "q", mode: "auto", scope: "samples" }, "2026-12-01T00:00:00Z");
  return answerOf({ ...turn, state: "done", query: completeQuery({ answer: "A [1].", ...values }) })!;
}

test("the verdict counts the claims of the draft that was returned", () => {
  const found = answer({
    evaluation_status: "below_threshold",
    best_attempt: 2,
    used_chunks: [chunk],
    attempt_history: [
      attempt({ claims: [{ text: "wrong", supported: false, documents: [] }] }),
      attempt({
        number: 2,
        claims: [
          { text: "right", supported: true, documents: [1] },
          { text: "wrong", supported: false, documents: [] },
        ],
      }),
    ],
  });
  assert.equal(verdictText(found.verdict), "1 of 2 claims supported");
  assert.equal(checkText(found), "1 of 2 claims supported");
  assert.equal(isUncovered(found), false);
  assert.deepEqual(found.cited, [1]);
});

const claims = (supported: number, unsupported: number) => [
  ...Array.from({ length: supported }, () => ({ text: "right", supported: true, documents: [1] })),
  ...Array.from({ length: unsupported }, () => ({ text: "wrong", supported: false, documents: [] })),
];

test("an answer below the threshold is described by its claims, not as a failure", () => {
  const nine = answer({
    evaluation_status: "below_threshold",
    evaluation_score: 0.9,
    best_attempt: 1,
    attempt_history: [attempt({ score: 0.9, claims: claims(9, 1) })],
  });
  assert.equal(checkText(nine), "9 of 10 claims supported");
  assert.equal(isUncovered(nine), false);
  const none = answer({ evaluation_status: "below_threshold", best_attempt: 1, attempt_history: [attempt({ claims: claims(0, 2) })] });
  assert.equal(isUncovered(none), true);
});

test("an answer that declines can make claims, and never has 0 of 0", () => {
  const declines = (list: Attempt["claims"]) =>
    answer({
      answer: "The documents do not state the fee. The rooms are heated [1].",
      evaluation_status: "abstained",
      best_attempt: 1,
      used_chunks: [chunk],
      attempt_history: [attempt({ abstained: true, claims: list, citations: [1] })],
    });
  const some = declines(claims(1, 0));
  assert.equal(some.verdict.kind, "abstained");
  assert.equal(claimsText(some.claims), "1 of 1 claim supported");
  assert.equal(checkText(some), "Not answered by the documents; 1 of 1 claim supported");
  assert.deepEqual(some.cited, [1]);
  assert.equal(isUncovered(some), true);
  const silent = declines([]);
  assert.equal(claimsText(silent.claims), null);
  assert.equal(checkText(silent), "Not answered by the documents");
});

test("recorded answers without claims show their grade, not a made-up count", () => {
  const found = answer({ evaluation_status: "passed", evaluation_score: 1, best_attempt: 1, attempt_history: [attempt({ score: 1 })] });
  assert.equal(verdictText(found.verdict), "Graded 1.00 of 1.00");
  assert.equal(isUncovered(found), false);
});

test("declining, finding nothing and not being checked are different things", () => {
  assert.equal(answer({ evaluation_status: "abstained" }).verdict.kind, "abstained");
  assert.equal(answer({ evaluation_status: "skipped" }).verdict.kind, "nothing_found");
  assert.equal(answer({ evaluation_status: "unavailable" }).verdict.kind, "unchecked");
});

test("an agent's evidence is numbered as its answer cites it, and an unapproved plan is no answer", () => {
  const turn = newTurn("t", { question: "q", mode: "agent", scope: "samples" }, "2026-12-01T00:00:00Z");
  const evidence = [
    { source: "a.md", text: "x" },
    { source: "tool:calculator", text: "3" },
  ];
  const found = answerOf({ ...turn, agent: completeAgent({ answer: "It is 3 [2].", evidence }) })!;
  assert.deepEqual(found.passages.map((p) => [p.number, p.tool]), [
    [1, null],
    [2, "calculator"],
  ]);
  assert.deepEqual(found.cited, [2]);
  assert.equal(answerOf({ ...turn, agent: completeAgent({ status: "awaiting_approval" }) }), null);
});
