// Things that happen at the same time, or in another order than usual.
import { LEASE, Workspace, expect, test } from "./fixtures.ts";
import { HYBRID, JUDGES } from "./answers.ts";

const SALARY = { name: "salary.txt", text: "The salary is 3,000 EUR." };
const DIARY = { name: "diary.txt", text: "A private note." };
const ENDED = "Your private session has ended";
const storedSession = () => localStorage.getItem("scrag.session.v1");

test("deleting everything in one tab ends the uploads that wait in another", async ({ page, api }) => {
  const ui = new Workspace(page);
  await ui.open();
  await ui.addFiles(LEASE);
  await expect(ui.left.getByTitle(`Read ${LEASE.name}`)).toBeVisible();
  const other = new Workspace(await page.context().newPage());
  await other.open();
  await other.left.getByRole("button", { name: "Delete all my data" }).click(); // only one click is left for the wait
  api.refuse("/documents", 429, "rate_limited", "Slow down.", 4, "POST");
  await ui.addFiles(SALARY, DIARY);
  await expect(ui.left).toContainText("The server takes a few files a minute.");

  await other.page.getByRole("button", { name: "Delete everything" }).click();
  await expect(other.page.getByRole("dialog")).toHaveCount(0);
  await page.waitForTimeout(4_500); // longer than the wait that the server asked for
  expect(api.count("POST", "/sessions")).toBe(1);
  expect(api.sessions.size).toBe(0);
  for (const { name } of [SALARY, DIARY]) {
    await expect(ui.left.getByRole("listitem").filter({ hasText: name })).toContainText(ENDED);
  }

  // It starts again when the person wants it to.
  await ui.left.getByRole("listitem").filter({ hasText: SALARY.name }).getByRole("button", { name: "Retry" }).click();
  await expect(ui.left.getByTitle(`Read ${SALARY.name}`)).toBeVisible();
  expect(api.count("POST", "/sessions")).toBe(2);
});

test("a file for a session that is gone is not sent to a new one by itself", async ({ page, api }) => {
  const ui = new Workspace(page);
  await ui.open();
  await ui.addFiles(LEASE);
  await expect(ui.left.getByTitle(`Read ${LEASE.name}`)).toBeVisible();
  // Deleted elsewhere, and the upload is the first to hear of it. If the session were gone for every request, one
  // that is still under way could tell the page before the files are added, and a new session would be right.
  api.refuse("/documents", 401, "session_required", "A valid session is required.");
  await ui.addFiles(SALARY, DIARY);
  for (const { name } of [SALARY, DIARY]) {
    await expect(ui.left.getByRole("listitem").filter({ hasText: name })).toContainText(ENDED);
  }
  expect(api.count("POST", "/sessions")).toBe(1);
  await ui.addFiles({ name: "new.txt", text: "Added on purpose." });
  await expect(ui.left.getByTitle("Read new.txt")).toBeVisible();
});

test("a deletion that can be undone survives a failed attempt to delete everything", async ({ page, api }) => {
  const ui = new Workspace(page);
  await ui.open();
  await ui.addFiles(LEASE);
  const row = ui.left.getByTitle(`Read ${LEASE.name}`);
  await expect(row).toBeVisible();
  await ui.left.getByRole("button", { name: `Delete ${LEASE.name}` }).click();
  api.refuse("/sessions/me", 503, "persistence_unavailable", "The database is busy.", null, "DELETE");
  await ui.left.getByRole("button", { name: "Delete all my data" }).click();
  await page.getByRole("button", { name: "Delete everything" }).click();
  await expect(page.getByRole("dialog")).toContainText("The database is busy.");
  await page.keyboard.press("Escape");
  await page.getByRole("button", { name: "Undo" }).click();
  await expect(row).toBeVisible();
});

test("a message about something else doesn't end the time to undo a deletion", async ({ page, api }) => {
  const ui = new Workspace(page);
  await ui.open();
  await ui.addFiles(LEASE);
  await expect(ui.left.getByTitle(`Read ${LEASE.name}`)).toBeVisible();
  await page.getByLabel("Documents to search").selectOption("samples");
  await ui.ask(HYBRID);
  const session = [...api.sessions.values()][0]!;
  await expect.poll(() => session.conversations.length).toBe(1);

  await ui.left.getByRole("button", { name: `Delete ${LEASE.name}` }).click();
  api.refuse(`/conversations/${session.conversations[0]!.id}`, 503, "persistence_unavailable", "Busy.", null, "PATCH");
  await ui.left.getByTitle(HYBRID, { exact: true }).hover();
  await ui.left.getByRole("button", { name: `Rename “${HYBRID}”` }).click();
  await page.keyboard.type("Search");
  await page.keyboard.press("Enter");
  await expect(ui.left.getByTitle(HYBRID, { exact: true })).toBeVisible(); // the old name is back
  expect(session.documents).toHaveLength(1);
  await page.getByRole("button", { name: "Undo" }).click();
  await expect(ui.left.getByTitle(`Read ${LEASE.name}`)).toBeVisible();
  await expect(page.getByText("The conversation could not be renamed.")).toBeVisible();
  expect(session.documents).toHaveLength(1);
});

test("a list of documents that arrives late doesn't replace a newer one", async ({ page, api }) => {
  const ui = new Workspace(page);
  await ui.open();
  const arrive = api.delay("GET", "/documents"); // asked for when there is a session: without the second file
  await ui.addFiles(LEASE, SALARY);
  const row = ui.left.getByTitle(`Read ${SALARY.name}`);
  await expect(row).toBeVisible();
  arrive();
  await page.waitForTimeout(500);
  await expect(row).toBeVisible();
});

test("a deleted conversation doesn't come back with a list from before", async ({ page, api }) => {
  const ui = new Workspace(page);
  await ui.open();
  await ui.ask(JUDGES);
  await ui.left.getByRole("button", { name: "Save new ones for 24 hours" }).click();
  await expect(ui.left.getByRole("button", { name: "Delete all my data" })).toBeVisible();
  await page.getByRole("button", { name: "New question" }).click();
  await ui.ask(HYBRID);
  const session = [...api.sessions.values()][0]!;
  await expect.poll(() => session.conversations.length).toBe(1);
  const row = ui.left.getByTitle(HYBRID, { exact: true });
  await expect(row).toBeVisible();
  const arrive = api.delay("GET", "/conversations");
  await page.getByRole("button", { name: "New question" }).click();
  await ui.ask(JUDGES);
  await row.hover();
  await ui.left.getByRole("button", { name: `Delete “${HYBRID}”` }).click();
  await page.getByRole("button", { name: "Dismiss" }).click();
  await expect.poll(() => session.conversations.length).toBe(1);
  arrive();
  await page.waitForTimeout(500);
  await expect(row).toHaveCount(0);
});

test("two tabs that start a session at once share one", async ({ page, api }) => {
  const ui = new Workspace(page);
  await ui.open();
  const release = api.hold("POST", "/sessions");
  await ui.addFiles(LEASE);
  await expect.poll(() => api.count("POST", "/sessions")).toBe(1);
  api.sessions.set("token-other", { documents: [], conversations: [] });
  await page.evaluate(() => {
    const expiresAt = new Date(Date.now() + 3600_000).toISOString();
    localStorage.setItem("scrag.session.v1", JSON.stringify({ token: "token-other", sessionId: "s", expiresAt }));
  });
  release();
  await expect(ui.left.getByTitle(`Read ${LEASE.name}`)).toBeVisible();
  expect(await page.evaluate(storedSession)).toContain("token-other");
  await expect.poll(() => [...api.sessions.keys()]).toEqual(["token-other"]); // nobody could delete a second one
  expect(api.sessions.get("token-other")!.documents).toHaveLength(1);
});

test("a document that is deleted and added again stays", async ({ page, api }) => {
  const ui = new Workspace(page);
  await ui.open();
  await ui.addFiles(LEASE);
  const row = ui.left.getByTitle(`Read ${LEASE.name}`);
  await expect(row).toBeVisible();
  await ui.left.getByRole("button", { name: `Delete ${LEASE.name}` }).click();
  await expect(row).toHaveCount(0);
  api.sameTextIsKept = true;
  await ui.addFiles(LEASE);
  await expect(row).toBeVisible();
  await expect(page.getByRole("button", { name: "Undo" })).toHaveCount(0);
  await page.waitForTimeout(8_500); // the time to undo it would be over
  await expect(row).toBeVisible();
  expect(api.count("DELETE", `/documents/${[...api.sessions.values()][0]!.documents[0]!.id}`)).toBe(0);
});

test("a document that is added again waits for its deletion", async ({ page, api }) => {
  const ui = new Workspace(page);
  await ui.open();
  await ui.addFiles(LEASE, SALARY, DIARY);
  for (const { name } of [LEASE, SALARY, DIARY]) await expect(ui.left.getByTitle(`Read ${name}`)).toBeVisible();
  api.sameTextIsKept = true;
  const first = [...api.sessions.values()][0]!.documents.find((doc) => doc.filename === LEASE.name)!.id;
  const release = api.hold("DELETE", `/documents/${first}`);
  // Each deletion carries out the one before it. The second is done before the first.
  for (const { name } of [LEASE, SALARY, DIARY]) await ui.left.getByRole("button", { name: `Delete ${name}` }).click();
  await expect.poll(() => [...api.sessions.values()][0]!.documents.map((doc) => doc.filename)).toEqual([LEASE.name, DIARY.name]);
  await ui.addFiles(LEASE);
  await page.waitForTimeout(500);
  release();
  await expect(ui.left.getByTitle(`Read ${LEASE.name}`)).toBeVisible();
  const kept = [...api.sessions.values()][0]!.documents.find((doc) => doc.filename === LEASE.name);
  expect(kept && kept.id !== first).toBe(true);
});

test("a document whose deletion overtakes its upload is sent again", async ({ page, api }) => {
  const ui = new Workspace(page);
  await ui.open();
  await ui.addFiles(LEASE, SALARY);
  for (const { name } of [LEASE, SALARY]) await expect(ui.left.getByTitle(`Read ${name}`)).toBeVisible();
  api.sameTextIsKept = true;
  await ui.left.getByRole("button", { name: `Delete ${LEASE.name}` }).click();
  const arrive = api.delay("POST", "/documents");
  const before = api.count("POST", "/documents");
  await ui.addFiles(LEASE);
  await expect.poll(() => api.count("POST", "/documents")).toBe(before + 1);
  await ui.left.getByRole("button", { name: `Delete ${SALARY.name}` }).click(); // carries out the first deletion
  await expect.poll(() => [...api.sessions.values()][0]!.documents.map((doc) => doc.filename)).toEqual([SALARY.name]);
  arrive();
  await expect(ui.left.getByTitle(`Read ${LEASE.name}`)).toBeVisible();
});
