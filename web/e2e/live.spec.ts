import { expect, test } from "@playwright/test";
import { API_ORIGIN } from "../playwright.config.ts";
import { LEASE, Workspace } from "./fixtures.ts";

// The same page against the real API, to find out where the fake one is wrong. It needs a local
// server with a database and loadtests/mock_llm.py as its language model, and room in the
// demo's limits, so it only runs when asked for: E2E_LIVE=1 npm run e2e -- live
test.skip(!process.env.E2E_LIVE, "needs a local API (E2E_LIVE=1)");
test.describe.configure({ mode: "serial" });

test("answers: sample, follow-up, unsupported claim, second search, nothing found", async ({ page }) => {
  const ui = new Workspace(page);
  await ui.open();
  const first = await ui.ask("What does the BM25 parameter k1 control?");
  await first.getByRole("button", { name: /^Source 1: / }).first().click();
  const passage = ui.panel.locator('[data-passage="1"]');
  await expect(passage).toBeFocused();
  await passage.getByRole("button", { name: "Open document" }).click();
  await expect(ui.panel.locator("mark").first()).toBeInViewport();

  const second = await ui.ask("Which value is typical? mock:unsupported");
  await expect(second).toContainText("Understood as");
  await expect(second).toContainText("1 of 2 claims supported");
  await expect(second.locator("[data-flagged]")).toHaveText("The mock provider was founded in 1850.");

  await page.getByRole("button", { name: "New question" }).click();
  await expect(await ui.ask("What does the guardrail do? mock:search")).toContainText("Searched again for “evaluation threshold”.");
  await expect(await ui.ask("Who won the cup? mock:none")).toContainText("The sample documents don't answer this");
});

test("a session: upload, own answers, whole document, conversations, deleting everything", async ({ page }) => {
  const ui = new Workspace(page);
  await ui.open();
  await ui.addFiles(LEASE, { name: "prices.csv", text: "item,price\nroom,40\nhall,120\n" }, { name: "damaged.pdf", text: "not a PDF" });
  await expect(ui.left.getByTitle("Read prices.csv")).toBeVisible({ timeout: 20_000 });
  await expect(ui.left.getByTitle(`Read ${LEASE.name}`)).toBeVisible({ timeout: 20_000 });
  await expect(ui.left.getByText("damaged.pdf", { exact: true })).toBeVisible();
  await expect(page.locator("#scope")).toHaveValue("session");

  const turn = await ui.ask("How long is the notice period?");
  await turn.getByRole("button", { name: /^Source 1: / }).first().click();
  await ui.panel.locator('[data-passage="1"]').getByRole("button", { name: "Open document" }).click();
  await expect(ui.panel.locator("mark").first()).toBeInViewport();

  const title = ui.left.getByTitle("How long is the notice period?", { exact: true });
  await expect(title).toBeVisible();
  await title.hover();
  await ui.left.getByRole("button", { name: /^Rename/ }).click();
  await page.keyboard.type("Notice period");
  await page.keyboard.press("Enter");
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("Notice period");
  await page.getByRole("button", { name: "New question" }).click();
  await ui.setMode("Agent");
  const task = "What does a room cost?";
  await ui.ask(task);
  await expect(ui.left.getByTitle(task, { exact: true })).toHaveText(/just now$/); // i.e. saved
  await page.waitForTimeout(500);
  await page.reload();
  // Each goes on with the documents that it was about.
  for (const [name, question] of [["Notice period", "How long is the notice period?"], [task, task]] as const) {
    await page.locator("#scope").selectOption("samples");
    await ui.left.getByTitle(name, { exact: true }).click();
    await expect(ui.turn(question)).toContainText("My documents");
    await expect(ui.turn(question)).toContainText("claims supported");
    await expect(page.locator("#scope")).toHaveValue("session");
  }

  await ui.left.getByRole("button", { name: "Delete all my data" }).click();
  await page.getByRole("button", { name: "Delete everything" }).click();
  await expect(ui.left).toContainText("Your questions are listed here.");
});

test("the agent, and Stop during a slow run", async ({ page }) => {
  const ui = new Workspace(page);
  await ui.open();
  await ui.setMode("Agent");
  const turn = await ui.ask("What does the evaluator check?");
  await expect(turn).toContainText("2 of 2 claims supported");
  await turn.getByRole("button", { name: "Checks", exact: true }).click();
  await expect(ui.panel).toContainText("Document search");
  await ui.setMode("Auto");
  const aborted = page.waitForEvent("requestfailed", (request) => request.url().startsWith(API_ORIGIN));
  await ui.send("What is a judge? mock:slow");
  await expect(ui.turn("What is a judge? mock:slow")).toContainText("Checking which passages are relevant");
  await ui.stop.click();
  await aborted;
  await expect(ui.turn("What is a judge? mock:slow")).toContainText("Stopped before there was an answer.");
});
