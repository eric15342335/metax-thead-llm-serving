import { defineConfig } from "vitest/config";

// Unit tests only; e2e/ holds the Playwright specs.
export default defineConfig({ test: { include: ["tests/**/*.test.ts"] } });
