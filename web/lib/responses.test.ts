import assert from "node:assert/strict";
import { test } from "node:test";
import { completeAgent, completeQuery, turnsFromMessages } from "./responses.ts";
import type { MessageRecord } from "./types.ts";

const message = (id: number, role: "user" | "assistant", content: string, metadata = {}): MessageRecord => ({
  id,
  role,
  content,
  metadata,
  created_at: "2026-11-10T00:00:00Z",
});

test("an answer recorded by an older server gets the fields it lacks", () => {
  const full = completeQuery({
    answer: "A.",
    evaluation_status: "passed",
    attempt_history: [{ number: 1, answer: "A.", score: 1 }] as never,
  });
  assert.deepEqual([full.searches, full.rejected_chunks, full.standalone_question], [[], [], null]);
  assert.deepEqual(full.attempt_history[0]?.claims, []);
  assert.equal(full.attempt_history[0]?.score, 1);
});

test("an older agent run gets its evidence from its steps, and [S1] becomes [1]", () => {
  const call = (tool: string, status: string, output: unknown) =>
    ({ index: 0, purpose: "", call: { tool, status, output, input: {}, error: null, latency_ms: 1 } }) as never;
  const run = completeAgent({
    answer: "Alpha [S1], so 180 [S3].",
    steps: [
      call("document_search", "ok", [
        { source: "a.md", text: "alpha" },
        { source: "b.md", text: "beta" },
      ]),
      call("calculator", "ok", { result: 180 }),
      call("document_search", "timeout", null),
    ],
  });
  assert.equal(run.answer, "Alpha [1], so 180 [3].");
  assert.deepEqual(run.evidence, [
    { source: "a.md", text: "alpha" },
    { source: "b.md", text: "beta" },
    { source: "tool:calculator", text: '{"result":180}' },
  ]);
});

test("a saved conversation comes back with its evidence, agent runs included", () => {
  const turns = turnsFromMessages([
    message(1, "user", "What is RAG?"),
    message(2, "assistant", "Retrieval [1].", {
      kind: "query",
      response: { evaluation_status: "passed", scope: "session", used_chunks: [{ source: "a.md", text: "x", score: 1 }] },
    }),
    message(3, "user", "And its cost?"),
    message(4, "assistant", "3 [1].", { kind: "agent", agent: { status: "completed", evidence: [{ source: "b.md", text: "3" }] } }),
  ]);
  assert.equal(turns[0]?.query?.answer, "Retrieval [1].");
  assert.equal(turns[0]?.query?.query, "What is RAG?");
  assert.equal(turns[0]?.query?.used_chunks[0]?.source, "a.md");
  assert.equal(turns[1]?.agent?.evidence[0]?.source, "b.md");
  assert.equal(turns[1]?.agent?.answer, "3 [1].");
});

test("a saved question remembers which documents it searched, whoever answered it", () => {
  const question = message(1, "user", "q");
  const scopes = [
    { kind: "agent", scope: "session", agent: { status: "completed" } },
    { kind: "query", scope: "all", response: { scope: "all" } },
    { scope: "session", evaluation_status: "passed" }, // before 0.8.0
    {},
  ].map((metadata) => turnsFromMessages([question, message(2, "assistant", "a", metadata)])[0]?.scope);
  assert.deepEqual(scopes, ["session", "all", "session", "samples"]);
  assert.equal(turnsFromMessages([question])[0]?.scope, "samples");
});

test("a conversation saved before 0.8.0 keeps its verdict and the names of its sources", () => {
  const [turn] = turnsFromMessages([
    message(1, "user", "What is RAG?"),
    message(2, "assistant", "Retrieval.", { evaluation_status: "passed", evaluation_score: 0.9, sources: ["a.md"] }),
  ]);
  assert.equal(turn?.query?.evaluation_score, 0.9);
  assert.deepEqual(turn?.sourceNames, ["a.md"]);
});

test("a question whose answer is missing is kept", () => {
  const turns = turnsFromMessages([message(1, "user", "Unanswered?"), message(2, "user", "Again?")]);
  assert.deepEqual(turns.map((turn) => [turn.question, turn.query]), [
    ["Unanswered?", null],
    ["Again?", null],
  ]);
});
