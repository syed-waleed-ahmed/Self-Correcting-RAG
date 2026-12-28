import { defineConfig } from "@playwright/test";

/** Where the page under test expects the API: NEXT_PUBLIC_API_BASE_URL of the build. */
export const API_ORIGIN = "http://127.0.0.1:8101";
const PAGE = "http://127.0.0.1:3101";

// The tests run against the exported site, in a browser that is installed already:
//   NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8101 npm run build && npm run e2e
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
    channel: process.env.E2E_CHANNEL ?? (process.platform === "win32" ? "msedge" : "chrome"),
    viewport: { width: 1440, height: 900 },
    trace: "retain-on-failure",
  },
  webServer: {
    command: `node --experimental-strip-types e2e/static-server.ts 3101 ${API_ORIGIN}`,
    url: PAGE,
    reuseExistingServer: !process.env.CI,
  },
});
