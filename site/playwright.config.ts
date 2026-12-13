import { defineConfig } from "@playwright/test";

// Runs against the built site (bun run build first). The installed Chrome is used, so no
// browser download is needed.
export default defineConfig({
  testDir: "e2e",
  timeout: 60_000,
  use: { baseURL: "http://localhost:4321", channel: "chrome" },
  webServer: {
    command: "bun run preview --port 4321",
    url: "http://localhost:4321/",
    reuseExistingServer: true,
    timeout: 60_000,
  },
});
