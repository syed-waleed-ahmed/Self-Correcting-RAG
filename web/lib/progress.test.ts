import assert from "node:assert/strict";
import { test } from "node:test";
import { nextStep, runSteps } from "./progress.ts";
import type { PipelineEvent, TraceEvent } from "./types.ts";

test("a corrected run tells of its second search and of the draft that was sent back", () => {
  const events: PipelineEvent[] = [
    { stage: "rewrite", status: "done", query: "What is k1?", ms: 300 },
    { stage: "retrieve", status: "done", search: 1, reason: "question", count: 5, ms: 3 },
    { stage: "guardrail", status: "done", search: 1, kept: 2, of: 5, sufficient: false, ms: 500 },
    { stage: "retrieve", status: "done", search: 2, reason: "insufficient", query: "k1 value", count: 1, ms: 3 },
    { stage: "retrieve", status: "done", search: 3, reason: "insufficient", query: "BM25 author", count: 0, ms: 3 },
    { stage: "guardrail", status: "done", search: 3, kept: 1, of: 1, sufficient: true, ms: 500 },
    { stage: "generate", status: "started", attempt: 1 },
    { stage: "generate", status: "done", attempt: 1, ms: 1500 },
    { stage: "evaluate", status: "ok", attempt: 1, passed: false, claims: 2, supported: 1, ms: 900 },
    { stage: "generate", status: "started", attempt: 2 },
  ];
  assert.deepEqual(
    runSteps(events).map((step) => [step.text, step.state, step.correction]),
    [
      ["Understood as “What is k1?”", "done", false],
      ["Found 5 passages", "done", false],
      ["2 of 5 passages are relevant, but not enough for an answer", "done", true],
      ["Searched again for “k1 value”: 1 passage more", "done", true],
      ["Searched again for “BM25 author”: nothing new", "done", true],
      ["1 of 1 passage is relevant", "done", false],
      ["Wrote an answer", "done", false],
      ["1 of 2 claims supported; sent back to be rewritten", "done", true],
      ["Writing draft 2", "running", false],
    ],
  );
});

test("a failed check is a failure, not a correction", () => {
  const [step] = runSteps([{ stage: "guardrail", status: "error", kept: 5, of: 5 }]);
  assert.deepEqual([step?.state, step?.correction], ["failed", false]);
});

test("a second search that fails has ended, and the run goes on", () => {
  const first: PipelineEvent = { stage: "retrieve", status: "done", search: 1, reason: "question", count: 5 };
  for (const [reason, next] of [["insufficient", "Writing an answer"], ["incomplete", "Finishing"]] as const) {
    const events: PipelineEvent[] = [first, { stage: "retrieve", status: "error", search: 2, reason, query: "q", count: 0 }];
    const step = runSteps(events)[1]!;
    assert.deepEqual([step.state, step.correction], ["failed", false]);
    assert.match(step.text, /search failed; going on/);
    assert.equal(nextStep(events, "auto"), next);
  }
});

test("an agent's trace, with the draft that its check sent back", () => {
  const trace = (seq: number, stage: TraceEvent["stage"], name: string, status = "ok", detail = ""): TraceEvent => ({
    seq,
    stage,
    name,
    status,
    detail,
    latency_ms: 10,
  });
  const events = [
    trace(1, "plan", "planner", "ok", "2 step(s)"),
    trace(2, "tool", "document_search"),
    trace(3, "tool", "calculator", "timeout"),
    trace(4, "synthesize", "writer"),
    trace(5, "verify", "evaluator", "ok", "score 0.50"),
    trace(6, "synthesize", "writer"),
  ];
  assert.deepEqual(
    runSteps(events).map((step) => step.text),
    [
      "Planned 2 steps",
      "Used document search",
      "The calculator took too long",
      "Wrote an answer",
      "Not all claims are supported; sent back to be rewritten",
      "Wrote draft 2",
    ],
  );
  assert.equal(nextStep(events, "agent"), "Checking the claims");
  assert.equal(nextStep([], "agent"), "Planning");
  assert.equal(nextStep([], "auto"), "Searching the documents");
});
