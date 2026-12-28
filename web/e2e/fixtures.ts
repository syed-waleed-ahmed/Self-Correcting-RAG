import { expect, test as base, type Locator, type Page } from "@playwright/test";
import { API_ORIGIN } from "../playwright.config.ts";
import { FakeApi } from "./fake-api.ts";

/** A page whose requests to the API end up at a fake one that belongs to the test. */
export const test = base.extend<{ api: FakeApi }>({
  api: [
    async ({ context }, use) => {
      const api = new FakeApi();
      const origin = await api.start();
      await context.route(`${API_ORIGIN}/**`, (route) =>
        route.continue({ url: route.request().url().replace(API_ORIGIN, origin) }),
      );
      const problems: string[] = [];
      const report = (text: string) => {
        // A refused request is part of some tests; a violated policy or a React error never is.
        // The second is what WebKit says of a request that was cut off by leaving the page: in the
        // console, or as an error of the page.
        if (text.startsWith("Failed to load resource") || text.endsWith("due to access control checks.")) return;
        problems.push(text);
      };
      context.on("weberror", (error) => report(error.error().message));
      context.on("console", (message) => {
        if (message.type() === "error") report(message.text());
      });
      await use(api);
      await api.stop();
      expect(problems).toEqual([]);
    },
    { auto: true },
  ],
});

export { expect };

/** The parts of the workspace, as someone who can't see it finds them. */
export class Workspace {
  readonly page: Page;
  readonly question: Locator;
  readonly panel: Locator;
  readonly left: Locator;
  readonly stop: Locator;

  constructor(page: Page) {
    this.page = page;
    this.question = page.locator("#question");
    this.panel = page.locator("[data-inspector]");
    this.left = page.getByRole("complementary", { name: "Conversations and documents" });
    this.stop = page.getByRole("button", { name: "Stop" });
  }

  async open(): Promise<void> {
    await this.page.goto("/");
    await expect(this.page.getByRole("heading", { level: 3, name: "Sample questions" })).toBeVisible();
  }

  turn(question: string): Locator {
    return this.page.getByRole("article", { name: question, exact: true });
  }

  /** The buttons for the mode are a list where there is no room for them. */
  async setMode(mode: "Auto" | "Search only" | "Agent"): Promise<void> {
    const list = this.page.getByRole("combobox", { name: "Mode" });
    if (await list.isVisible()) await list.selectOption(mode);
    else await this.page.locator("label", { hasText: mode }).click();
  }

  async send(question: string): Promise<void> {
    await this.question.fill(question);
    await this.question.press("Enter");
  }

  /** Asks and waits until the run has ended. */
  async ask(question: string): Promise<Locator> {
    await this.send(question);
    const turn = this.turn(question).last();
    await expect(turn).toBeVisible();
    await expect(this.stop).toHaveCount(0);
    return turn;
  }

  async addFiles(...files: { name: string; text: string }[]): Promise<void> {
    await this.page
      .getByLabel("Files to add")
      .setInputFiles(files.map(({ name, text }) => ({ name, mimeType: "text/plain", buffer: Buffer.from(text) })));
  }
}

export const LEASE = {
  name: "rental-agreement.txt",
  text: "Notice\n\nThe notice period is three months to the end of a calendar month. Notice has to be given in writing.",
};
