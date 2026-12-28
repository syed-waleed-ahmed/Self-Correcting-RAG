import { mkdirSync } from "node:fs";
import AxeBuilder from "@axe-core/playwright";
import type { Page } from "@playwright/test";
import { CALCULATION, COMPARE, HYBRID, JUDGES, NOTICE, PRICE, WHICH_CONSTANT, WORLD_CUP } from "./answers.ts";
import type { FakeApi } from "./fake-api.ts";
import { LEASE, Workspace, expect, test } from "./fixtures.ts";

// Every state at every width in both themes: nothing overflows, and axe finds nothing. Which browser
// runs which of them is in playwright.config.ts.
// With E2E_SHOTS=<folder> each one is also saved as an image, to be looked at.
const SHOTS = process.env.E2E_SHOTS;
if (SHOTS) mkdirSync(SHOTS, { recursive: true });

type State = (ui: Workspace, page: Page, api: FakeApi) => Promise<void>;

/** Opens the panel where it isn't open yet, i.e. on everything but a wide screen. */
const checks = async (ui: Workspace, question: string) => {
  await ui.turn(question).getByRole("button", { name: "Checks", exact: true }).click();
  await expect(ui.panel).toBeVisible();
};

const STATES: Record<string, State> = {
  start: async (ui) => ui.open(),
  answer: async (ui) => {
    await ui.open();
    await ui.ask(HYBRID);
  },
  "follow-up": async (ui) => {
    await ui.open();
    await ui.ask(HYBRID);
    await ui.ask(WHICH_CONSTANT);
    await checks(ui, WHICH_CONSTANT);
  },
  passage: async (ui, page) => {
    await ui.open();
    const turn = await ui.ask(HYBRID);
    await turn.getByRole("button", { name: "Source 2: hybrid-search-rrf.md" }).click();
    await expect(page.locator('[data-passage="2"]')).toBeInViewport();
  },
  document: async (ui, page) => {
    await ui.open();
    const turn = await ui.ask(HYBRID);
    await turn.getByRole("button", { name: "Source 2: hybrid-search-rrf.md" }).click();
    await page.locator('[data-passage="2"]').getByRole("button", { name: "Open document" }).click();
    await expect(ui.panel.locator("mark").first()).toBeInViewport();
  },
  running: async (ui, _page, api) => {
    await ui.open();
    api.holdAt("evaluate");
    await ui.send(JUDGES);
    await expect(ui.stop).toBeVisible();
    await ui.page.waitForTimeout(300);
  },
  abstained: async (ui) => {
    await ui.open();
    await ui.ask(WORLD_CUP);
  },
  "abstained-with-claims": async (ui) => {
    await ui.open();
    await ui.ask(PRICE);
  },
  unsupported: async (ui) => {
    await ui.open();
    await ui.ask(JUDGES);
  },
  long: async (ui) => {
    await ui.open();
    await ui.ask(COMPARE);
  },
  agent: async (ui, page) => {
    await ui.open();
    await ui.setMode("Agent");
    await ui.ask(CALCULATION);
    await checks(ui, CALCULATION);
  },
  search: async (ui, page) => {
    await ui.open();
    await ui.setMode("Search only");
    await ui.ask(HYBRID);
  },
  documents: async (ui, page) => {
    await ui.open();
    await ui.ask(HYBRID);
    if (page.viewportSize()!.width < 1024) await page.getByRole("button", { name: "Open menu" }).click();
    await ui.addFiles(LEASE, { name: "damaged.txt", text: "%broken%" }, { name: "holiday-photo-from-the-harbour-in-rotterdam.png", text: "x" });
    await expect(page.locator("#scope")).toHaveValue("session");
    await expect(page.getByText("The file could not be read as text")).toBeVisible();
  },
  "documents-gone": async (ui, page, api) => {
    const small = page.viewportSize()!.width < 1024;
    await ui.open();
    if (small) await page.getByRole("button", { name: "Open menu" }).click();
    await ui.addFiles(LEASE);
    await expect(page.locator("#scope")).toHaveValue("session");
    if (small) await page.keyboard.press("Escape");
    await ui.ask(NOTICE);
    [...api.sessions.values()][0]!.documents = [];
    await page.reload();
    if (small) await page.getByRole("button", { name: "Open menu" }).click();
    await page.getByTitle(NOTICE, { exact: true }).click();
    await expect(page.getByText("Your documents are gone")).toBeVisible();
  },
  failed: async (ui, _page, api) => {
    await ui.open();
    api.refuse("/query/stream", 500, "internal_error", "Something went wrong on the server.");
    await ui.ask(JUDGES);
    await expect(ui.turn(JUDGES)).toContainText("Request 01234567");
  },
  waking: async (ui, page, api) => {
    api.sleep();
    await page.goto("/");
    await expect(page.getByText("The server is waking up")).toBeVisible();
    await ui.send(HYBRID);
  },
  spent: async (ui, _page, api) => {
    api.live = { remaining: 0, client_remaining: 0 };
    await ui.open();
    await ui.ask(JUDGES);
  },
  about: async (_ui, page) => {
    await page.goto("/about/");
    await expect(page.getByRole("heading", { name: "About SCRAG" })).toBeVisible();
  },
};

for (const [width, height] of [
  [375, 740],
  [768, 1024],
  [1440, 900],
] as const) {
  for (const colorScheme of ["light", "dark"] as const) {
    test.describe(`${width} px, ${colorScheme}`, () => {
      test.use({ viewport: { width, height }, colorScheme, hasTouch: width < 1024 });
      for (const [name, show] of Object.entries(STATES)) {
        test(name, async ({ page, api, browserName }) => {
          await show(new Workspace(page), page, api);
          await page.evaluate(() => document.fonts.ready);
          if (SHOTS) await page.screenshot({ path: `${SHOTS}/${name}-${width}-${colorScheme}.png` });
          expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
          // axe 4.14 crashes the page's process in Playwright's Firefox 159 while it looks at the left
          // panel. What it checks is the same document in every browser.
          if (browserName === "firefox") return;
          const { violations } = await new AxeBuilder({ page }).analyze();
          expect(violations.map(({ id, nodes }) => `${id}: ${nodes.map((node) => node.html).join("\n")}`)).toEqual([]);
        });
      }
    });
  }
}
