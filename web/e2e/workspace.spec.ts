import { readFileSync } from "node:fs";
import {
  CALCULATION,
  HYBRID,
  JUDGES,
  NOTICE,
  PRICE,
  REINDEX,
  UNSUPPORTED,
  WHICH_CONSTANT,
  WHICH_CONSTANT_ALONE,
  WORLD_CUP,
} from "./answers.ts";
import { LEASE, Workspace, expect, test } from "./fixtures.ts";

test("a citation shows its passage, opens it in the panel and in the whole document", async ({ page, api }) => {
  const ui = new Workspace(page);
  await ui.open();
  await page.getByRole("button", { name: HYBRID }).click();
  const turn = ui.turn(HYBRID);
  await expect(turn).toContainText("4 of 4 claims supported");
  await expect(turn).toContainText("recorded answer of");
  await expect(page.getByRole("status").filter({ hasText: "Answer ready. 4 of 4 claims supported." })).toBeAttached();
  expect(api.live.remaining).toBe(24);

  const citation = turn.getByRole("button", { name: "Source 2: hybrid-search-rrf.md" });
  await citation.hover();
  await expect(page.getByRole("tooltip")).toContainText("RRF needs no training and no score calibration");
  await page.mouse.move(0, 0);
  await expect(page.getByRole("tooltip")).toHaveCount(0);
  await turn.getByRole("button", { name: "Source 1: hybrid-search-rrf.md" }).last().focus();
  await page.keyboard.press("Tab");
  await expect(citation).toBeFocused();
  await expect(page.getByRole("tooltip")).toBeVisible();
  await page.keyboard.press("Enter");

  const passage = ui.panel.locator('[data-passage="2"]');
  await expect(passage).toBeFocused();
  await expect(passage).toBeInViewport();
  await expect(passage.locator("mark").first()).toContainText("RRF needs no training");
  await passage.getByRole("button", { name: "Open document" }).click();
  await expect(ui.panel.getByRole("heading", { name: "hybrid-search-rrf.md" })).toBeFocused();
  const marked = ui.panel.locator("mark");
  await expect(marked.first()).toBeInViewport();
  expect((await marked.allTextContents()).join(" ")).toMatch(/^RRF needs no training.*can be inspected\.$/s);
  await expect(ui.panel).toContainText("Hybrid search runs a dense vector search"); // the rest of it as well

  await ui.panel.getByRole("button", { name: "Passages" }).click();
  await expect(passage).toBeFocused();
  await page.keyboard.press("Escape");
  await expect(ui.panel).toBeHidden();
  await expect(citation).toBeFocused();
});

test("a follow-up without a session sends the history and shows how it was understood and corrected", async ({ page, api }) => {
  const ui = new Workspace(page);
  await ui.open();
  await ui.ask(HYBRID);
  const release = api.holdAt("evaluate");
  await ui.send(WHICH_CONSTANT);
  const turn = ui.turn(WHICH_CONSTANT);
  await expect(turn).toContainText("Searched again for “RRF constant k value SCRAG”: 2 passages more");
  // The answer before it keeps its own place and verdict, and the new one has none yet.
  await expect(turn).not.toContainText("claims supported");
  await expect(ui.turn(HYBRID)).toContainText("4 of 4 claims supported");
  release();
  await expect(turn).toContainText("2 of 2 claims supported");
  await expect(turn).toContainText(`Understood as “${WHICH_CONSTANT_ALONE}”`);
  await expect(turn).toContainText("Draft 1 was sent back; this is draft 2.");
  const { body } = api.last("/query/stream")!;
  expect(body.conversation_id).toBeNull();
  expect(body.history).toEqual([{ question: HYBRID, answer: expect.stringContaining("Reciprocal Rank Fusion") }]);

  await turn.getByRole("button", { name: "Checks", exact: true }).click();
  await expect(ui.panel).toContainText("Repeated because the first passages were not enough");
  await expect(ui.panel.getByRole("region", { name: "Text of draft 2" }).locator("del")).not.toHaveCount(0);
  await expect(ui.panel).toContainText("2 kept, 1 left out");
  await expect(ui.panel).toContainText("3.4 s");
  await expect(ui.panel).toContainText("3,532");
});

test("a question that the documents don't cover offers the agent and spends nothing by itself", async ({ page, api }) => {
  const ui = new Workspace(page);
  await ui.open();
  const turn = await ui.ask(WORLD_CUP);
  await expect(turn).toContainText("The sample documents don't answer this");
  await expect(turn).not.toContainText("claims supported");
  const offer = turn.getByRole("button", { name: "Run as agent (2 runs)" });
  await expect(offer).toBeVisible();
  expect(api.count("POST", "/agent/run/stream")).toBe(0);
  await offer.click();
  await expect(page.getByRole("article")).toHaveCount(2);
  await expect.poll(() => api.last("/agent/run/stream")?.body.task).toBe(WORLD_CUP);
});

test("an answer that declines still shows its text, its sources and its claims", async ({ page }) => {
  const ui = new Workspace(page);
  await ui.open();
  const turn = await ui.ask(PRICE);
  await expect(turn).toContainText("The sample documents don't answer this");
  await expect(turn).toContainText("1 of 2 claims supported");
  await expect(turn.locator("[data-flagged]")).toHaveText("Its database costs 25 EUR.");
  await turn.getByRole("button", { name: "Source 1: free-tier-deployment.md" }).click();
  await expect(ui.panel.locator('[data-passage="1"]')).toBeFocused();
});

test("a second search that fails is a failed step, not a failed run", async ({ page, api }) => {
  api.secondSearchFails = true;
  const ui = new Workspace(page);
  await ui.open();
  await ui.ask(HYBRID);
  const release = api.holdAt("generate");
  await ui.send(WHICH_CONSTANT);
  const turn = ui.turn(WHICH_CONSTANT);
  await expect(turn).toContainText("Another search failed; going on with the passages found before");
  await expect(turn).toContainText("Writing an answer");
  release();
  await expect(turn).toContainText("2 of 2 claims supported");
  await turn.getByRole("button", { name: "Checks", exact: true }).click();
  await expect(ui.panel).toContainText("This search failed. The answer rests on the passages found before.");
});

test("an unsupported claim is pointed out in the text and below it", async ({ page }) => {
  const ui = new Workspace(page);
  await ui.open();
  const turn = await ui.ask(JUDGES);
  await expect(turn).toContainText("2 of 3 claims supported");
  await expect(turn.locator("[data-flagged]")).toHaveText(UNSUPPORTED);
  await expect(turn.getByRole("listitem").filter({ hasText: UNSUPPORTED })).toBeVisible();
  await expect(turn).toContainText("the next one was no better, so it is kept");
});

test("Stop ends the run on the server, and Retry starts it again in its place", async ({ page, api }) => {
  const ui = new Workspace(page);
  await ui.open();
  const release = api.holdAt("evaluate");
  await ui.send(JUDGES);
  await expect(ui.turn(JUDGES)).toContainText("Wrote an answer");
  await ui.stop.click();
  await expect(ui.turn(JUDGES)).toContainText("Stopped before there was an answer.");
  await expect.poll(() => api.last("/query/stream")?.aborted).toBe(true);
  release();
  await ui.turn(JUDGES).getByRole("button", { name: "Retry" }).click();
  await expect(ui.turn(JUDGES)).toContainText("2 of 3 claims supported");
  await expect(page.getByRole("article")).toHaveCount(1);
});

test("a run goes on while the About page is open", async ({ page, api }) => {
  const ui = new Workspace(page);
  await ui.open();
  const release = api.holdAt("evaluate");
  await ui.send(JUDGES);
  await expect(ui.turn(JUDGES)).toContainText("Wrote an answer");
  await page.getByRole("link", { name: "About" }).click();
  await expect(page.getByRole("heading", { name: "About SCRAG" })).toBeVisible();
  release();
  await page.getByRole("link", { name: "Back to the workspace" }).click();
  await expect(ui.turn(JUDGES)).toContainText("2 of 3 claims supported");
});

test("Run live repeats the turn's own mode and documents, whatever the composer is set to", async ({ page, api }) => {
  const ui = new Workspace(page);
  await ui.open();
  const turn = await ui.ask(HYBRID);
  await ui.setMode("Agent");
  await expect(turn).toContainText("4 of 4 claims supported"); // changing the mode leaves it alone
  await ui.turn(HYBRID).first().getByRole("button", { name: "Run live" }).click();
  await expect(page.getByRole("article")).toHaveCount(2);
  await expect(ui.stop).toHaveCount(0);
  expect(api.count("POST", "/agent/run/stream")).toBe(0);
  const { body } = api.last("/query/stream")!;
  expect(body).toMatchObject({ query: HYBRID, scope: "samples", use_cache: false });
});

test("Search only lists passages without a live run", async ({ page, api }) => {
  const ui = new Workspace(page);
  await ui.open();
  await ui.setMode("Search only");
  const turn = await ui.ask(HYBRID);
  await expect(turn).toContainText("5 passages, best match first");
  expect(api.live.remaining).toBe(24);
  await turn.getByRole("button", { name: /bm25-keyword-search/ }).click();
  await expect(ui.panel.locator('[data-passage="3"]')).toBeFocused();
});

test("the agent shows its plan, its tools and what it checked", async ({ page, api }) => {
  const ui = new Workspace(page);
  await ui.open();
  await ui.setMode("Agent");
  const release = api.holdAt("synthesize");
  await ui.send(CALCULATION);
  const turn = ui.turn(CALCULATION);
  await expect(turn).toContainText("Planned 2 steps");
  await expect(turn).toContainText("Used the calculator");
  release();
  await expect(turn).toContainText("2 of 2 claims supported");
  await turn.getByRole("button", { name: "Checks", exact: true }).click();
  await expect(ui.panel).toContainText("60 * 3");
  await expect(ui.panel).toContainText("Returned 180");
  await turn.getByRole("button", { name: "Source 2: The calculator" }).click();
  await expect(ui.panel.locator('[data-passage="2"]')).toContainText('"result": 180');
});

test("an agent run that changes something waits for approval", async ({ page, api }) => {
  api.demoMode = false;
  const ui = new Workspace(page);
  await ui.open();
  await ui.setMode("Agent");
  const turn = await ui.ask(REINDEX);
  await expect(turn).toContainText("The agent needs approval");
  await turn.getByRole("button", { name: "Show the plan" }).click();
  await expect(ui.panel).toContainText("needs approval");
  await turn.getByRole("button", { name: "Approve and run" }).click();
  await expect(page.getByRole("article")).toHaveCount(2);
  const approved = () => api.last("/agent/run/stream")?.body.approved_tools;
  await expect.poll(approved).toEqual(["reindex_documents"]);
  expect(api.last("/agent/run/stream")?.body.approved_steps).toEqual([{ tool: "reindex_documents", input: {} }]);
});

test("files go up one after another, wait for the rate limit, and keep their own errors", async ({ page, api }) => {
  const ui = new Workspace(page);
  await ui.open();
  await ui.addFiles(LEASE, { name: "damaged.txt", text: "%broken%" }, { name: "photo.png", text: "x" }, { name: "notes.txt", text: "Notes" });
  await expect(ui.left).toContainText("This type of file is not supported.");
  const damaged = ui.left.getByRole("alert").filter({ hasText: "The file could not be read as text" });
  await expect(damaged).toContainText("(empty, encrypted or malformed).");
  await expect(damaged.getByText("Request 01234567", { exact: true })).toBeVisible();
  await expect(ui.left.getByTitle("Read notes.txt")).toBeVisible();

  api.refuse("/documents", 429, "rate_limited", "Slow down.", 2, "POST");
  await ui.addFiles({ name: "later.txt", text: "Later" });
  await expect(ui.left).toContainText("The server takes a few files a minute.");
  await expect(ui.left.getByTitle("Read later.txt")).toBeVisible();

  // Someone who adds a document wants to ask about it.
  await expect(page.getByLabel("Documents to search")).toHaveValue("session");
  const turn = await ui.ask(NOTICE);
  await expect(turn).toContainText("three months");
  await turn.getByRole("button", { name: `Source 1: ${LEASE.name}` }).click();
  await ui.panel.getByRole("button", { name: "Open document" }).click();
  await expect(ui.panel.locator("mark").first()).toBeVisible();
});

test("a daily limit ends the batch at once, without a retry", async ({ page, api }) => {
  const ui = new Workspace(page);
  await ui.open();
  api.refuse("/sessions", 429, "client_session_quota_exceeded", "", 40_000);
  await ui.addFiles(LEASE, { name: "notes.txt", text: "Notes" });
  await expect(ui.left.getByText("You started as many sessions as the demo allows in a day.")).toHaveCount(2);
  await expect(ui.left.getByRole("button", { name: "Retry" })).toHaveCount(0);
  expect(api.count("POST", "/sessions")).toBe(1);
  await expect(await ui.ask(HYBRID)).toContainText("4 of 4 claims supported");
});

test("files can be dropped on the page", async ({ page }) => {
  const ui = new Workspace(page);
  await ui.open();
  const files = await page.evaluateHandle(({ name, text }) => {
    const transfer = new DataTransfer();
    transfer.items.add(new File([text], name, { type: "text/plain" }));
    return transfer;
  }, LEASE);
  await page.dispatchEvent("main", "dragenter", { dataTransfer: files });
  await expect(page.getByText("Drop the files to add them to your documents")).toBeVisible();
  await page.dispatchEvent("main", "drop", { dataTransfer: files });
  await expect(ui.left.getByTitle(`Read ${LEASE.name}`)).toBeVisible();
});

test("a deleted document can be brought back", async ({ page, api }) => {
  const ui = new Workspace(page);
  await ui.open();
  await ui.addFiles(LEASE);
  const row = ui.left.getByTitle(`Read ${LEASE.name}`);
  await expect(row).toBeVisible();
  await ui.left.getByRole("button", { name: `Delete ${LEASE.name}` }).click();
  await expect(row).toHaveCount(0);
  await page.getByRole("button", { name: "Undo" }).click();
  await expect(row).toBeVisible();
  expect([...api.sessions.values()][0]!.documents).toHaveLength(1);
});

test("saved conversations are searched, renamed, deleted and opened again", async ({ page, api }) => {
  const ui = new Workspace(page);
  await ui.open();
  await ui.ask(HYBRID);
  await ui.left.getByRole("button", { name: "Save new ones for 24 hours" }).click();
  await expect(ui.left.getByRole("button", { name: "Delete all my data" })).toBeVisible();
  for (const question of [HYBRID, JUDGES]) {
    await page.getByRole("button", { name: "New question" }).click();
    await expect(ui.question).toBeFocused();
    await ui.ask(question);
  }
  const session = [...api.sessions.values()][0]!;
  await expect.poll(() => session.conversations.length).toBe(2);
  await ui.left.getByLabel("Search conversations").fill("judges");
  await expect(ui.left.getByTitle(HYBRID, { exact: true })).toHaveCount(0);
  await ui.left.getByLabel("Search conversations").fill("");

  await ui.left.getByTitle(JUDGES, { exact: true }).hover();
  await ui.left.getByRole("button", { name: `Rename “${JUDGES}”` }).click();
  await page.keyboard.type("Judges");
  await page.keyboard.press("Enter");
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("Judges");
  await expect.poll(() => session.conversations.map((c) => c.title)).toContain("Judges");

  await ui.left.getByRole("button", { name: "Delete “Judges”" }).click();
  await expect(ui.left.getByTitle("Judges", { exact: true })).toHaveCount(0);
  await page.getByRole("button", { name: "Dismiss" }).click();
  await expect.poll(() => session.conversations.length).toBe(1);

  await page.reload();
  await ui.left.getByTitle(HYBRID, { exact: true }).click();
  await expect(ui.turn(HYBRID)).toContainText("4 of 4 claims supported");
});

test("a reopened conversation goes on with the documents that it was about", async ({ page, api }) => {
  const ui = new Workspace(page);
  const scope = page.getByLabel("Documents to search");
  await ui.open();
  await ui.addFiles(LEASE);
  await expect(scope).toHaveValue("session");
  await ui.ask(NOTICE);
  await page.getByRole("button", { name: "New question" }).click();
  await ui.setMode("Agent");
  await ui.ask(CALCULATION);
  await page.getByRole("button", { name: "New question" }).click();
  await ui.setMode("Auto");
  await scope.selectOption("all");
  await ui.ask(JUDGES);

  // Once with what is in the page, once with what is saved.
  for (const reload of [false, true]) {
    if (reload) {
      await page.reload();
      await expect(scope).toHaveValue("samples");
    }
    await ui.left.getByTitle(CALCULATION, { exact: true }).click();
    await expect(ui.turn(CALCULATION)).toContainText("My documents");
    await expect(scope).toHaveValue("session");
    await ui.left.getByTitle(JUDGES, { exact: true }).click();
    await expect(ui.turn(JUDGES)).toBeVisible();
    await expect(scope).toHaveValue("all");
    await ui.left.getByTitle(NOTICE, { exact: true }).click();
    await expect(ui.turn(NOTICE)).toBeVisible();
    await expect(scope).toHaveValue("session");
  }
  await ui.ask(HYBRID);
  expect(api.last("/query/stream")!.body).toMatchObject({ query: HYBRID, scope: "session" });
});

test("a conversation whose documents are gone goes on with the samples, and says so", async ({ page, api }) => {
  const ui = new Workspace(page);
  const scope = page.getByLabel("Documents to search");
  const note = page.getByText("Your documents are gone, so questions now search the sample documents.");
  await ui.open();
  await ui.addFiles(LEASE);
  await expect(scope).toHaveValue("session");
  await ui.ask(NOTICE);
  const remove = ui.left.getByRole("button", { name: `Delete ${LEASE.name}` });
  await remove.click();
  await expect(note).toBeVisible();
  await expect(scope).toHaveValue("samples");
  await page.getByRole("button", { name: "Undo" }).click();
  await expect(note).toHaveCount(0);
  await expect(scope).toHaveValue("session");

  await remove.click();
  await page.getByRole("button", { name: "Dismiss" }).click();
  await expect.poll(() => [...api.sessions.values()][0]!.documents.length).toBe(0);
  await page.reload();
  await ui.left.getByTitle(NOTICE, { exact: true }).click();
  await expect(ui.turn(NOTICE)).toContainText("My documents");
  await expect(note).toBeVisible();
  await expect(scope).toHaveValue("samples");
  await ui.ask(HYBRID);
  expect(api.last("/query/stream")!.body.scope).toBe("samples");
  await expect(note).toHaveCount(0);
});

test("the list says which conversations are not saved", async ({ page }) => {
  const ui = new Workspace(page);
  const row = (question: string) => ui.left.getByTitle(question, { exact: true });
  await ui.open();
  await ui.ask(HYBRID);
  await page.getByRole("button", { name: "New question" }).click();
  await ui.ask(JUDGES);
  await expect(ui.left.getByText("Kept until you close this page.")).toBeInViewport();
  await ui.addFiles(LEASE);
  await expect(page.getByLabel("Documents to search")).toHaveValue("session");
  await expect(ui.left.getByText("Kept until you close this page.")).toHaveCount(0);
  await expect(ui.left).toContainText("Documents and saved conversations are deleted in 24 h.");
  await expect(row(HYBRID)).toContainText("only in this page");
  // It goes on in the open conversation, which began before the session. On the server the
  // conversation starts here, and so does its title.
  await ui.ask(WORLD_CUP);
  await expect(row(WORLD_CUP)).toContainText("partly saved");
  await page.getByRole("button", { name: "New question" }).click();
  await ui.ask(NOTICE);
  await expect(row(NOTICE)).toHaveText(/just now$/);
  await page.reload();
  await expect(row(NOTICE)).toBeVisible();
  await expect(row(HYBRID)).toHaveCount(0);
});

for (const [width, height] of [
  [1366, 650],
  [1528, 651],
  [1440, 900],
] as const) {
  test(`the list of conversations keeps three rows at ${width}x${height}`, async ({ page }) => {
    await page.setViewportSize({ width, height });
    const ui = new Workspace(page);
    await ui.open();
    await ui.addFiles(LEASE, { name: "notes.txt", text: "Notes" }, { name: "damaged.txt", text: "%broken%" });
    await expect(ui.left.getByRole("alert")).toBeVisible();
    await expect(ui.left.getByTitle("Read notes.txt")).toBeVisible();
    for (const question of [HYBRID, JUDGES, PRICE, WORLD_CUP]) {
      await page.getByRole("button", { name: "New question" }).click();
      await ui.ask(question);
    }
    for (const question of [WORLD_CUP, PRICE, JUDGES]) {
      await expect(ui.left.getByTitle(question, { exact: true })).toBeInViewport({ ratio: 1 });
    }
    // The documents keep their place, and the footer never moves.
    await expect(ui.left.getByRole("heading", { name: /My documents/ })).toBeInViewport({ ratio: 1 });
    await expect(ui.left.getByTitle(`Read ${LEASE.name}`)).toBeInViewport({ ratio: 1 });
    await expect(ui.left.getByRole("link", { name: "About" })).toBeInViewport({ ratio: 1 });
  });
}

test("deleting everything asks first, and leaves the focus in the page", async ({ page, api }) => {
  const ui = new Workspace(page);
  await ui.open();
  await ui.addFiles(LEASE);
  const wipe = ui.left.getByRole("button", { name: "Delete all my data" });
  await wipe.click();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("dialog")).toHaveCount(0);
  await expect(wipe).toBeFocused();
  await page.keyboard.press("Enter");
  await page.getByRole("button", { name: "Delete everything" }).click();
  await expect(page.getByRole("dialog")).toHaveCount(0);
  await expect(page.getByRole("button", { name: "New question" })).toBeFocused();
  expect(api.sessions.size).toBe(0);
  await expect(ui.left).toContainText("Your questions are listed here.");
});

test("deleting everything stops the uploads too, and none of them starts a new session", async ({ page, api }) => {
  const ui = new Workspace(page);
  await ui.open();
  await ui.addFiles(LEASE);
  await expect(ui.left.getByTitle(`Read ${LEASE.name}`)).toBeVisible();
  const release = api.hold("POST", "/documents");
  await ui.addFiles({ name: "salary.txt", text: "The salary is 3,000 EUR." }, { name: "diary.txt", text: "A private note." });
  await expect.poll(() => api.count("POST", "/documents")).toBe(2);
  await ui.left.getByRole("button", { name: "Delete all my data" }).click();
  await page.getByRole("button", { name: "Delete everything" }).click();
  await expect(page.getByRole("dialog")).toHaveCount(0);
  release(); // the server gets to the upload after the session is gone
  await page.waitForTimeout(500);
  expect(api.count("POST", "/sessions")).toBe(1);
  expect(api.count("POST", "/documents")).toBe(2);
  expect(api.sessions.size).toBe(0);
  await expect(ui.left).not.toContainText("salary.txt");
  await expect(ui.left).not.toContainText("diary.txt");
});

const storeSession = (token: string) => {
  const expiresAt = new Date(Date.now() + 3600_000).toISOString();
  localStorage.setItem("scrag.session.v1", JSON.stringify({ token, sessionId: "s", expiresAt }));
};
const storedSession = () => localStorage.getItem("scrag.session.v1");

test("an ended session doesn't block questions about the samples", async ({ page, api }) => {
  const ui = new Workspace(page);
  await ui.open();
  await ui.addFiles(LEASE);
  await expect(page.getByLabel("Documents to search")).toHaveValue("session");
  await page.getByLabel("Documents to search").selectOption("samples");
  api.sessions.clear();
  await expect(await ui.ask(HYBRID)).toContainText("4 of 4 claims supported");
  expect(await page.evaluate(storedSession)).toBeNull();
});

test("an old tab doesn't delete the session that another one has started since", async ({ page, api }) => {
  const ui = new Workspace(page);
  await ui.open();
  await ui.addFiles(LEASE);
  await expect(page.getByLabel("Documents to search")).toHaveValue("session");
  await page.getByLabel("Documents to search").selectOption("samples");
  // Its session ends while the newer one is stored without this tab noticing.
  api.sessions.clear();
  api.sessions.set("token-newer", { documents: [], conversations: [] });
  await page.evaluate(storeSession, "token-newer");
  await expect(await ui.ask(HYBRID)).toContainText("4 of 4 claims supported");
  expect(await page.evaluate(storedSession)).toContain("token-newer");
});

test("a question asked while the server wakes up runs as soon as it is there", async ({ page, api }) => {
  const wake = api.sleep();
  const ui = new Workspace(page);
  await page.goto("/");
  await expect(page.getByText("The server is waking up")).toBeVisible();
  await ui.send(HYBRID);
  await expect(ui.turn(HYBRID)).toContainText("Waiting for the server");
  wake();
  await expect(ui.turn(HYBRID)).toContainText("4 of 4 claims supported");
  await expect(page.getByText("The server is waking up")).toHaveCount(0);
});

test("without a network the page stays usable and goes on when it is back", async ({ page, context }) => {
  const ui = new Workspace(page);
  await ui.open();
  await ui.ask(HYBRID);
  await context.setOffline(true);
  await expect(page.getByText("You are offline.")).toBeVisible();
  await ui.send(JUDGES);
  await expect(ui.turn(JUDGES)).toContainText("Waiting for the server");
  await expect(ui.turn(HYBRID)).toContainText("4 of 4 claims supported");
  await context.setOffline(false);
  await expect(ui.turn(JUDGES)).toContainText("2 of 3 claims supported");
});

test("the samples still work when the live runs are used up", async ({ page, api }) => {
  api.live = { remaining: 0, client_remaining: 0 };
  const ui = new Workspace(page);
  await ui.open();
  await expect(page.getByText("The demo's live runs for today are used up; new ones come in 5 h.")).toBeVisible();
  const turn = await ui.ask(JUDGES);
  await expect(turn).toContainText("These questions have a recorded answer:");
  await turn.getByRole("button", { name: HYBRID }).click();
  await expect(ui.turn(HYBRID)).toContainText("4 of 4 claims supported");
});

test("without a database there are no uploads, and questions work", async ({ page, api }) => {
  api.hasDatabase = false;
  const ui = new Workspace(page);
  await ui.open();
  await expect(ui.left).toContainText("This server has no database");
  await expect(ui.left.getByRole("button", { name: "Add" })).toHaveCount(0);
  await expect(await ui.ask(HYBRID)).toContainText("4 of 4 claims supported");
});

test("an answer can be copied and exported", async ({ page, context, browserName }) => {
  // Only Chromium lets a test read the clipboard. The others get one of the test's own: WebKit
  // would use the real one of the person who runs this.
  const own = browserName !== "chromium";
  if (!own) await context.grantPermissions(["clipboard-read", "clipboard-write"]);
  await page.addInitScript((replace) => {
    if (!replace) return;
    let copied = "";
    const clipboard = { writeText: async (text: string) => void (copied = text), readText: async () => copied };
    Object.defineProperty(navigator, "clipboard", { value: clipboard });
  }, own);
  const ui = new Workspace(page);
  await ui.open();
  const turn = await ui.ask(HYBRID);
  await turn.getByRole("button", { name: "Copy" }).click();
  await expect(turn.getByRole("button", { name: "Copied" })).toBeVisible();
  expect(await page.evaluate(() => navigator.clipboard.readText())).toContain("[2] hybrid-search-rrf.md");
  const download = page.waitForEvent("download");
  await turn.getByRole("button", { name: "Export" }).click();
  const file = await download;
  expect(file.suggestedFilename()).toMatch(/\.md$/);
  const text = readFileSync((await file.path())!, "utf8");
  expect(text).toContain(HYBRID);
  expect(text).toContain("4 of 4 claims supported");
});

test("the composer grows, sends with Enter and breaks the line with Shift+Enter", async ({ page, api }) => {
  const ui = new Workspace(page);
  await ui.open();
  await ui.question.focus();
  const before = (await ui.question.boundingBox())!.height;
  await page.keyboard.type("first line");
  await page.keyboard.press("Shift+Enter");
  await page.keyboard.type("second line");
  expect((await ui.question.boundingBox())!.height).toBeGreaterThan(before);
  expect(api.count("POST", "/query/stream")).toBe(0);
  await page.keyboard.press("Enter");
  await expect(ui.question).toHaveValue("");
  const sent = () => api.calls.find((call) => call.path === "/query/stream")?.body.query;
  await expect.poll(sent).toBe("first line\nsecond line");
});

test("the former pages lead to the workspace", async ({ page }) => {
  await page.goto("/agent/");
  await expect(page.getByRole("heading", { name: "Give the agent a task" })).toBeVisible();
  await page.goto("/documents/");
  await expect(page.getByRole("heading", { name: "Ask the documents" })).toBeVisible();
});

test("links on the About page look like links", async ({ page }) => {
  await page.goto("/about/");
  await expect(page.getByRole("link", { name: "evaluation page" })).toHaveCSS("text-decoration-line", "underline");
  await expect(page.getByRole("link", { name: "Back to the workspace" })).toHaveCSS("border-top-width", "1px");
});

test.describe("on a phone", () => {
  test.use({ viewport: { width: 375, height: 740 }, hasTouch: true });

  test("the drawer and the sheet keep the focus and give it back", async ({ page }) => {
    const ui = new Workspace(page);
    await ui.open();
    const menu = page.getByRole("button", { name: "Open menu" });
    await menu.click();
    const drawer = page.getByRole("dialog", { name: "Conversations and documents" });
    await expect(drawer).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(drawer).toHaveCount(0);
    await expect(menu).toBeFocused();

    const turn = await ui.ask(HYBRID);
    const citation = turn.getByRole("button", { name: "Source 2: hybrid-search-rrf.md" });
    await citation.tap();
    const sheet = page.getByRole("dialog", { name: "Sources and checks" });
    await expect(sheet.locator('[data-passage="2"]')).toBeInViewport();
    await sheet.getByRole("button", { name: "Close panel" }).click();
    await expect(sheet).toHaveCount(0);
    await expect(citation).toBeFocused();
  });
});
