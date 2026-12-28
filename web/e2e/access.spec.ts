// What differs between browsers and between people: a keyboard only, a screen reader, a finger,
// Safari's way with the focus, contrast themes. A real screen reader is not part of this: the
// tests check the roles, names and live regions that it is given.
import type { Locator, Page } from "@playwright/test";
import { HYBRID } from "./answers.ts";
import { LEASE, Workspace, expect, test } from "./fixtures.ts";

const CITATION = "Source 2: hybrid-search-rrf.md";
const said = (page: Page, text: string) => page.getByRole("status").filter({ hasText: text });

/** Moves the focus with the keyboard until it is on `target`. */
async function tabTo(target: Locator, key: "Tab" | "Shift+Tab" = "Tab"): Promise<void> {
  for (let i = 0; i < 80; i++) {
    if (await target.evaluate((element) => element === document.activeElement)) return;
    await target.page().keyboard.press(key);
  }
  throw new Error(`${key} does not lead to ${target}`);
}

/** Clicks as Safari does: the button does not get the focus. */
const clickLikeSafari = (button: Locator) => button.evaluate((element: HTMLElement) => element.click());

test("ask, open a citation and come back, add a document, delete it and undo, with the keyboard only", async ({ page }) => {
  await page.clock.install();
  const ui = new Workspace(page);
  await ui.open();
  await tabTo(ui.question);
  await page.keyboard.type(HYBRID);
  await page.keyboard.press("Enter");
  await expect(said(page, "Answer ready. 4 of 4 claims supported.")).toBeAttached();
  await expect(ui.turn(HYBRID).getByRole("heading", { level: 2 })).toHaveText(HYBRID);

  const citation = ui.turn(HYBRID).getByRole("button", { name: CITATION });
  await tabTo(citation, "Shift+Tab");
  await page.keyboard.press("Enter");
  const passage = page.getByRole("complementary", { name: "Sources and checks" }).locator('[data-passage="2"]');
  await expect(passage).toBeFocused();
  await expect(passage).toHaveAttribute("aria-current", "true");
  await page.keyboard.press("Escape");
  await expect(citation).toBeFocused();

  const add = ui.left.getByRole("button", { name: "Add" });
  await tabTo(add, "Shift+Tab");
  const chooser = page.waitForEvent("filechooser");
  await page.keyboard.press("Enter");
  await (await chooser).setFiles({ name: LEASE.name, mimeType: "text/plain", buffer: Buffer.from(LEASE.text) });
  await expect(said(page, `${LEASE.name} is ready.`)).toBeAttached();

  const row = ui.left.getByRole("button", { name: LEASE.name }).first();
  await tabTo(ui.left.getByRole("button", { name: `Delete ${LEASE.name}` }));
  await page.keyboard.press("Enter");
  await expect(row).toHaveCount(0);
  await expect(said(page, `Deleted “${LEASE.name}”.`)).toBeAttached();
  // Undo comes to the keyboard, and waits for as long as it has the focus.
  await expect(page.getByRole("button", { name: "Undo" })).toBeFocused();
  await page.clock.fastForward(60_000);
  await page.keyboard.press("Enter");
  await expect(row).toBeVisible();
  await expect(add).toBeFocused();
});

test("a deletion with the mouse leaves the focus in the list, and its time runs out", async ({ page, api }) => {
  await page.clock.install();
  const ui = new Workspace(page);
  await ui.open();
  await ui.addFiles(LEASE);
  await ui.left.getByRole("button", { name: `Delete ${LEASE.name}` }).click();
  await expect(ui.left.getByRole("button", { name: "Add" })).toBeFocused();
  await page.mouse.move(0, 0);
  await page.clock.fastForward(9_000);
  await expect(page.getByRole("button", { name: "Undo" })).toHaveCount(0);
  await expect.poll(() => [...api.sessions.values()][0]!.documents.length).toBe(0);
});

test("a button that is clicked in Safari gets the focus back as well", async ({ page }) => {
  const ui = new Workspace(page);
  await ui.open();
  const turn = await ui.ask(HYBRID);
  const citation = turn.getByRole("button", { name: CITATION });
  await clickLikeSafari(citation);
  await expect(ui.panel.locator('[data-passage="2"]')).toBeFocused();
  await clickLikeSafari(ui.panel.getByRole("button", { name: "Close panel" }));
  await expect(citation).toBeFocused();

  await ui.addFiles(LEASE);
  const wipe = ui.left.getByRole("button", { name: "Delete all my data" });
  await clickLikeSafari(wipe);
  const dialog = page.getByRole("dialog", { name: "Delete all your data?" });
  await expect(dialog).toHaveAccessibleDescription(/removed from the server.*can't be undone/);
  await page.keyboard.press("Escape");
  await expect(wipe).toBeFocused();
});

test("the Enter that accepts a suggestion of an input method does not send", async ({ page, api }) => {
  const ui = new Workspace(page);
  await ui.open();
  await ui.question.fill("にほんご");
  const init = { key: "Enter", keyCode: 229, bubbles: true, cancelable: true };
  await ui.question.evaluate((box, event) => box.dispatchEvent(new KeyboardEvent("keydown", event)), init);
  await expect(ui.question).toHaveValue("にほんご");
  expect(api.count("POST", "/query/stream")).toBe(0);
});

test("nothing glides with reduced motion", async ({ page }) => {
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.addInitScript(() => {
    const scroll = Element.prototype.scrollIntoView;
    Element.prototype.scrollIntoView = function (options) {
      if (typeof options === "object" && options.behavior === "smooth") document.documentElement.dataset.glided = "";
      scroll.call(this, options);
    };
  });
  const ui = new Workspace(page);
  await ui.open();
  await (await ui.ask(HYBRID)).getByRole("button", { name: CITATION }).click();
  await expect(ui.panel.locator('[data-passage="2"]')).toBeInViewport();
  await expect(page.locator("html")).not.toHaveAttribute("data-glided");
});

test("a contrast theme still shows what is chosen", async ({ page, browserName }) => {
  test.skip(browserName === "webkit", "WebKit has no forced colors, and neither has Safari");
  await page.emulateMedia({ forcedColors: "active" });
  const ui = new Workspace(page);
  await ui.open();
  const background = (label: string) =>
    page.locator("label", { hasText: label }).evaluate((element) => getComputedStyle(element).backgroundColor);
  expect(await background("Auto")).not.toBe(await background("Search only"));
  expect(await background("System")).not.toBe(await background("Dark"));
  const underline = (tab: string) =>
    ui.panel.getByRole("tab", { name: tab }).evaluate((element) => getComputedStyle(element).borderBottomColor);
  expect(await underline("Sources")).not.toBe(await underline("Checks"));
});

for (const [device, viewport] of [
  ["on a phone", { width: 375, height: 740 }],
  ["on a tablet", { width: 820, height: 1180 }],
] as const) {
  test.describe(device, () => {
    test.use({ viewport, hasTouch: true });

    test("buttons are large enough for a finger", async ({ page }) => {
      const ui = new Workspace(page);
      // Numbers inside a sentence are as small as its text; an invisible margin makes them easier to hit.
      const small = () =>
        page.locator("button, a, select, summary, label:has(input)").evaluateAll((all) =>
          all
            .filter((element) => !element.closest("p, [data-inspector] li li") && element.checkVisibility() && !element.matches(".sr-only"))
            .filter((element) => !/^\[\d+\]$/.test(element.textContent ?? "") && element.getBoundingClientRect().height < 43.5)
            .map((element) => element.outerHTML.slice(0, 200)),
        );
      await ui.open();
      expect(await small()).toEqual([]);
      const turn = await ui.ask(HYBRID);
      await turn.getByRole("button", { name: "Sources", exact: true }).tap();
      await expect(ui.panel).toBeVisible();
      expect(await small()).toEqual([]);
      await ui.panel.getByRole("button", { name: "Close panel" }).tap();
      await turn.getByRole("button", { name: "Checks", exact: true }).tap();
      await expect(ui.panel).toBeVisible();
      expect(await small()).toEqual([]);
      await ui.panel.getByRole("button", { name: "Close panel" }).tap();
      await page.getByRole("button", { name: "Open menu" }).tap();
      await ui.addFiles(LEASE);
      await expect(page.getByTitle(`Read ${LEASE.name}`)).toBeVisible();
      await page.getByRole("dialog").locator("summary").tap();
      expect(await small()).toEqual([]);
    });
  });
}

test.describe("on a phone", () => {
  test.use({ viewport: { width: 375, height: 740 }, hasTouch: true });

  test("a tap on a citation opens its passage and its document, without a preview", async ({ page }) => {
    const ui = new Workspace(page);
    await ui.open();
    await page.getByRole("button", { name: HYBRID }).tap();
    const turn = ui.turn(HYBRID);
    await expect(turn).toContainText("4 of 4 claims supported");
    const citation = turn.getByRole("button", { name: CITATION });
    await citation.tap();
    const sheet = page.getByRole("dialog", { name: "Sources and checks" });
    await expect(sheet.locator('[data-passage="2"] mark').first()).toBeInViewport();
    await expect(page.getByRole("tooltip")).toHaveCount(0);
    await sheet.locator('[data-passage="2"]').getByRole("button", { name: "Open document" }).tap();
    await expect(sheet.getByRole("heading", { name: "hybrid-search-rrf.md" })).toBeFocused();
    await expect(sheet.locator("mark").first()).toBeInViewport();
    await sheet.getByRole("button", { name: "Close panel" }).tap();
    await expect(sheet).toHaveCount(0);
    await expect(citation).toBeFocused();
    await expect(page.getByRole("tooltip")).toHaveCount(0);
  });

  test("the drawer has its own undo and its own announcements", async ({ page, api }) => {
    const ui = new Workspace(page);
    await ui.open();
    await page.getByRole("button", { name: "Open menu" }).tap();
    const drawer = page.getByRole("dialog", { name: "Conversations and documents" });
    await ui.addFiles(LEASE);
    // What is outside an open dialog, a screen reader does not hear.
    await expect(said(page, `${LEASE.name} is ready.`).and(drawer.getByRole("status"))).toBeAttached();
    const row = drawer.getByTitle(`Read ${LEASE.name}`);
    const remove = drawer.getByRole("button", { name: `Delete ${LEASE.name}` });
    await remove.tap();
    await expect(row).toHaveCount(0);
    await drawer.getByRole("button", { name: "Undo" }).tap();
    await expect(row).toBeVisible();
    await remove.tap();
    await drawer.getByRole("button", { name: "Close menu" }).tap();
    // The offer goes on where the drawer was.
    await page.getByRole("button", { name: "Undo" }).tap();
    await expect(page.getByRole("button", { name: "Undo" })).toHaveCount(0);
    expect([...api.sessions.values()][0]!.documents).toHaveLength(1);
  });

  test("closing a panel never opens the keyboard", async ({ page }) => {
    const ui = new Workspace(page);
    await ui.open();
    const sources = page.getByRole("button", { name: "Sources and checks" });
    await sources.tap();
    await page.getByRole("button", { name: "Close panel" }).tap();
    await expect(page.getByRole("dialog")).toHaveCount(0);
    await expect(sources).toBeFocused();

    const menu = page.getByRole("button", { name: "Open menu" });
    await menu.tap();
    await page.getByRole("dialog").locator("summary").tap();
    await page.getByRole("dialog").getByRole("button", { name: "chunking.md" }).tap();
    await expect(page.getByRole("heading", { name: "chunking.md" })).toBeFocused();
    await page.getByRole("button", { name: "Close panel" }).tap();
    await expect(page.getByRole("dialog")).toHaveCount(0);
    await expect(menu).toBeFocused();
  });
});
