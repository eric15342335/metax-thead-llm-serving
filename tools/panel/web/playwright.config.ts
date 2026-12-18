import { defineConfig } from "@playwright/test";

// Tests the built dist/ (run `bun run build` first) against the mock API; no SSH involved.
export default defineConfig({
  testDir: "tests",
  testMatch: "*.spec.ts",
  fullyParallel: true,
  use: {
    // Locally the installed Chrome is used, so no browser download is needed.
    channel: process.env.CI ? undefined : "chrome",
    baseURL: "http://127.0.0.1:4174",
    viewport: { width: 1280, height: 800 },
  },
  webServer: {
    command: "bun scripts/mock-api.mjs --port 4174",
    url: "http://127.0.0.1:4174/",
  },
});
