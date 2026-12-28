import assert from "node:assert/strict";
import { test } from "node:test";
import { completeAgent, completeQuery, turnsFromMessages } from "./responses.ts";
import {
  NO_THREADS,
  historyFor,
  keptWhere,
  listed,
  newTurn,
  scopeOf,
  searchable,
  threadsReducer,
  titleFrom,
  turnFromSaved,
  type ThreadsAction,
  type ThreadsState,
} from "./threads.ts";

const at = "2026-12-01T10:00:00Z";
const turn = (id: string, question: string) => newTurn(id, { question, mode: "auto", scope: "samples" }, at);
const run = (...actions: ThreadsAction[]) => actions.reduce(threadsReducer, NO_THREADS);
const finished = (turnId: string, answer: string, serverId: string | null = null): ThreadsAction => ({
  type: "finished",
  threadId: "a",
  turnId,
  result: { query: completeQuery({ answer }) },
  serverId,
  at,
});
const record = (id: string, title: string, updated_at = at) => ({ id, title, created_at: at, updated_at, message_count: 2 });

test("a new question never shows the answer of the one before", () => {
  const state = run(
    { type: "ask", threadId: "a", turn: turn("1", "first") },
    finished("1", "one"),
    { type: "ask", threadId: "a", turn: turn("2", "second") },
  );
  assert.deepEqual(state.threads[0]?.turns.map((t) => [t.question, t.query?.answer ?? null, t.state]), [
    ["first", "one", "done"],
    ["second", null, "waiting"],
  ]);
});

test("nothing that arrives after a stop changes the turn", () => {
  const state = run(
    { type: "ask", threadId: "a", turn: turn("1", "q") },
    { type: "stopped", threadId: "a", turnId: "1" },
    { type: "progress", threadId: "a", turnId: "1", event: { stage: "retrieve", status: "done" } },
    finished("1", "late"),
  );
  assert.deepEqual([state.threads[0]?.turns[0]?.state, state.threads[0]?.turns[0]?.query], ["stopped", null]);
});

test("a run that ends while another conversation is open lands in its own", () => {
  const state = run(
    { type: "ask", threadId: "a", turn: turn("1", "q") },
    { type: "open", threadId: null },
    finished("1", "one", "s1"),
  );
  assert.equal(state.activeId, null);
  assert.equal(state.threads[0]?.turns[0]?.query?.answer, "one");
  assert.equal(state.threads[0]?.serverId, "s1");
});

test("the server's list adds, renames and removes saved conversations and leaves this page's own", () => {
  let state: ThreadsState = run({ type: "ask", threadId: "a", turn: turn("1", "only here") });
  state = threadsReducer(state, { type: "synced", records: [record("s1", "one"), record("s2", "two")] });
  assert.deepEqual(state.threads.map((t) => t.title).sort(), ["one", "only here", "two"]);
  state = threadsReducer(state, { type: "renamed", threadId: "s1", title: "mine" });
  state = threadsReducer(state, { type: "synced", records: [record("s1", "one")] });
  assert.deepEqual(state.threads.map((t) => t.title).sort(), ["mine", "only here"]);
});

test("a deleted conversation is hidden until it is undone, and closes if it is open", () => {
  let state = run({ type: "ask", threadId: "a", turn: turn("1", "q") }, { type: "hidden", threadId: "a", hidden: true });
  assert.deepEqual([listed(state.threads, "").length, state.activeId], [0, null]);
  state = threadsReducer(state, { type: "hidden", threadId: "a", hidden: false });
  assert.equal(listed(state.threads, "").length, 1);
});

test("when the session ends, what was read here stays and the rest goes", () => {
  let state = run({ type: "ask", threadId: "a", turn: turn("1", "q") }, finished("1", "one", "s1"));
  state = threadsReducer(state, { type: "synced", records: [record("s1", "q"), record("s2", "never opened")] });
  state = threadsReducer(state, { type: "sessionEnded" });
  assert.deepEqual(state.threads.map((t) => [t.id, t.serverId]), [["a", null]]);
});

test("the search matches every word of a title, in any order", () => {
  const state = run(
    { type: "ask", threadId: "a", turn: turn("1", "How does hybrid search work?") },
    { type: "ask", threadId: "b", turn: turn("2", "What is BM25?") },
  );
  assert.deepEqual(listed(state.threads, "search HYBRID").map((t) => t.id), ["a"]);
  assert.equal(listed(state.threads, "").length, 2);
});

test("a follow-up gets the last three answered questions before it", () => {
  const state = run(
    ...["1", "2", "3", "4"].flatMap((id): ThreadsAction[] => [
      { type: "ask", threadId: "a", turn: turn(id, `q${id}`) },
      finished(id, `a${id}`),
    ]),
    { type: "ask", threadId: "a", turn: turn("5", "q5") },
    { type: "stopped", threadId: "a", turnId: "5" },
  );
  const thread = state.threads[0];
  assert.deepEqual(historyFor(thread).map((t) => t.question), ["q2", "q3", "q4"]);
  assert.deepEqual(historyFor(thread, "2"), [{ question: "q1", answer: "a1" }]);
  assert.deepEqual(historyFor(undefined), []);
});

test("a follow-up searches what the last question of its conversation searched", () => {
  const messages = [
    { id: 1, role: "user" as const, content: "q", metadata: {}, created_at: at },
    { id: 2, role: "assistant" as const, content: "a", metadata: { kind: "agent" as const, scope: "session" as const, agent: {} }, created_at: at },
  ];
  const state = run(
    { type: "synced", records: [record("s1", "Saved")] },
    { type: "loaded", threadId: "s1", turns: turnsFromMessages(messages).map((saved) => turnFromSaved("t", saved)) },
    { type: "ask", threadId: "a", turn: { ...turn("1", "q"), scope: "session" } },
    { type: "ask", threadId: "a", turn: { ...turn("2", "q"), scope: "all" } },
  );
  const scopes = Object.fromEntries(state.threads.map((thread) => [thread.id, scopeOf(thread)]));
  assert.deepEqual(scopes, { s1: "session", a: "all" });
  assert.equal(scopeOf(undefined), null);
});

test("without documents of one's own only the samples can be searched", () => {
  assert.deepEqual([searchable("session", true), searchable("all", true)], ["session", "all"]);
  assert.deepEqual([searchable("session", false), searchable("all", false)], ["samples", "samples"]);
  // Not known yet: the choice stands until the list of documents says otherwise.
  assert.equal(searchable("session", null), "session");
});

test("a conversation says how much of it is saved", () => {
  const kept = (...turns: Partial<ReturnType<typeof turn>>[]) =>
    keptWhere({ serverId: "s1", turns: turns.map((t) => ({ ...turn("1", "q"), state: "done" as const, ...t })) });
  const saved = { query: completeQuery({ history_saved: true }) };
  const unsaved = { query: completeQuery({ history_saved: null }) };
  assert.equal(kept(saved, { agent: completeAgent({ history_saved: true }) }), "server");
  assert.equal(kept(unsaved, saved), "both"); // it began before the session did
  assert.equal(kept(saved, { search: { query: "q", retrieval_mode: "hybrid", chunks: [] } }), "both");
  assert.equal(kept(saved, { state: "stopped" }), "server"); // nothing of it could be lost
  assert.equal(kept(), "server"); // known from the server's list, but not opened yet
  assert.equal(keptWhere({ serverId: null, turns: [turn("1", "q")] }), "page");
});

test("what was saved in a session that has ended is not saved any more", () => {
  const saved = (id: string, serverId: string): ThreadsAction[] => [
    { type: "ask", threadId: "a", turn: turn(id, "q") },
    { type: "finished", threadId: "a", turnId: id, result: { query: completeQuery({ history_saved: true }) }, serverId, at },
  ];
  for (const end of [{ type: "sessionEnded" }, { type: "detached", threadId: "a" }] satisfies ThreadsAction[]) {
    assert.equal(keptWhere(run(...saved("1", "s1")).threads[0]!), "server");
    assert.equal(keptWhere(run(...saved("1", "s1"), end).threads[0]!), "page");
    assert.equal(keptWhere(run(...saved("1", "s1"), end, ...saved("2", "s2")).threads[0]!), "both");
  }
});

test("a conversation that arrives a second time doesn't replace what was asked since", () => {
  const state = run(
    { type: "synced", records: [record("s1", "Saved")] },
    { type: "loaded", threadId: "s1", turns: [turn("1", "old")] },
    { type: "ask", threadId: "s1", turn: turn("2", "new") },
    { type: "loaded", threadId: "s1", turns: [turn("1", "old")] },
  );
  assert.deepEqual(state.threads[0]!.turns.map((t) => t.question), ["old", "new"]);
});

test("a deleted conversation stays known, so that it can be undone and an older list doesn't show it", () => {
  const deleted: ThreadsAction[] = [
    { type: "synced", records: [record("s1", "Saved"), record("s2", "Other")] },
    { type: "hidden", threadId: "s1", hidden: true },
    { type: "synced", records: [record("s2", "Other")] },
  ];
  assert.equal(run(...deleted).threads.find((t) => t.id === "s1")?.serverId, "s1");
  const late = run(...deleted, { type: "synced", records: [record("s1", "Saved"), record("s2", "Other")] });
  assert.deepEqual(listed(late.threads, "").map((t) => t.id), ["s2"]);
});

test("a title is the question in one line, cut when it is long", () => {
  assert.equal(titleFrom("  What\nis  this? "), "What is this?");
  assert.equal(titleFrom("x".repeat(200)).length, 80);
});
