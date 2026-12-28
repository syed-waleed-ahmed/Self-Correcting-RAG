import { defineConfig, devices } from "@playwright/test";

/** Where the page under test expects the API: NEXT_PUBLIC_API_BASE_URL of the build. */
export const API_ORIGIN = "http://127.0.0.1:8101";
const PAGE = "http://127.0.0.1:3101";

// Chromium is the browser that is installed already; Firefox and WebKit are Playwright's own.
const installed = { channel: process.env.E2E_CHANNEL ?? (process.platform === "win32" ? "msedge" : "chrome") };
const desktop = { viewport: { width: 1440, height: 900 } };

export default defineConfig({
  testDir: "e2e",
  timeout: 30_000,
  expect: { timeout: 7_000 },
  fullyParallel: true,
  workers: 3,
  forbidOnly: Boolean(process.env.CI),
  reporter: process.env.CI ? "github" : "list",
  use: {
    baseURL: PAGE,
    trace: "retain-on-failure",
  },
  projects: [
    { name: "chromium", use: { ...installed, ...desktop } },
    { name: "firefox", use: { browserName: "firefox", ...desktop } },
    { name: "webkit", use: { browserName: "webkit", ...desktop } },
    { name: "android", use: { ...devices["Pixel 7"], ...installed } },
    { name: "iphone", use: devices["iPhone 15"] },
  ],
  webServer: {
    command: `node --experimental-strip-types e2e/static-server.ts 3101 ${API_ORIGIN}`,
    url: PAGE,
    reuseExistingServer: !process.env.CI,
  },
});
