import AxeBuilder from "@axe-core/playwright";
import { expect, type Page, test } from "@playwright/test";

const WCAG = ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa"];

async function openNode(page: Page) {
  await page.getByRole("table").getByRole("button", { name: "node-1" }).click();
  await expect(page.getByRole("heading", { level: 1, name: "node-1" })).toBeVisible();
}

async function openTab(page: Page, name: string) {
  await openNode(page);
  await page.getByRole("tab", { name }).click();
}

const VIEWS: Record<string, (page: Page) => Promise<void>> = {
  "All nodes": async (page) => {
    await expect(page.getByText("12/3").first()).toBeVisible();
  },
  Overview: async (page) => {
    await openNode(page);
    await expect(page.getByText("12 running, 3 queued")).toBeVisible();
  },
  "KV & Spec": async (page) => {
    await openTab(page, "KV & Spec");
    await expect(page.locator("svg.recharts-surface")).toHaveCount(3);
  },
  Actions: async (page) => {
    await openTab(page, "Actions");
    await page.getByRole("button", { name: "Restart" }).click();
    await expect(page.getByRole("button", { name: "Confirm restart" })).toBeVisible();
  },
  Logs: async (page) => {
    await openTab(page, "Logs");
    await expect(page.getByRole("log", { name: "Server log tail" })).toBeVisible();
    await expect(page.getByText(/of 500 lines/)).toBeVisible();
  },
  "Deploy dialog": async (page) => {
    await page.getByRole("button", { name: "Deploy new" }).click();
    await expect(page.getByRole("dialog", { name: "Deploy new" })).toBeVisible();
  },
  "Command palette": async (page) => {
    await openNode(page);
    await page.keyboard.press("Control+k");
    await expect(page.getByRole("dialog", { name: "Command palette" })).toBeVisible();
  },
  "Live output": async (page) => {
    await openNode(page);
    await page.getByRole("button", { name: "Status", exact: true }).click();
    const drawer = page.getByRole("region", { name: "Live output" });
    await expect(drawer.getByText("Exit 0").last()).toBeVisible();
    await expect(drawer.locator(".xterm")).toContainText("READY mock service");
  },
};

for (const theme of ["light", "dark"] as const) {
  for (const [name, open] of Object.entries(VIEWS)) {
    test(`${name} has no WCAG violations in the ${theme} theme`, async ({ page }) => {
      await page.emulateMedia({ colorScheme: theme, reducedMotion: "reduce" });
      await page.goto("/");
      await open(page);
      const { violations } = await new AxeBuilder({ page }).withTags(WCAG).analyze();
      expect(
        violations.map(({ id, nodes }) => ({ id, nodes: nodes.map((node) => node.html) })),
      ).toEqual([]);
    });
  }
}
