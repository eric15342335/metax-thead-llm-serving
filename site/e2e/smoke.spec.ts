import { expect, test } from "@playwright/test";

test("home shows the current setups and the featured comparison", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("heading", { level: 1 })).toContainText("MetaX C550");
  await expect(page.locator("table.setups tbody tr").first()).toBeVisible();
  await expect(page.locator("#featured-chart svg")).toBeVisible();
});

test("results index filters runs and charts the default cohort", async ({ page }) => {
  await page.goto("/results/");
  const rows = page.locator("tbody tr[data-id]");
  const current = await rows.evaluateAll((all) => all.filter((r) => !(r as HTMLElement).hidden).length);
  expect(current).toBeGreaterThan(0);
  await expect(page.locator("#compare-chart svg")).toBeVisible();
  await page.getByRole("button", { name: /^All incl/ }).click();
  const every = await rows.evaluateAll((all) => all.filter((r) => !(r as HTMLElement).hidden).length);
  expect(every).toBe(await rows.count());
  expect(page.url()).toContain("status=all");
});

test("a run page has metadata, a chart and its numbers in HTML", async ({ page }) => {
  await page.goto("/results/20261213-c550-glm-5.3-flash-mtp-b1-64/");
  await expect(page.getByRole("heading", { name: "Run Metadata" })).toBeVisible();
  await expect(page.locator("#run-chart svg")).toBeVisible();
  await expect(page.locator("table.levels").first()).toContainText("968.4");
  await page.getByRole("button", { name: "TTFT (p50 & p95)" }).first().click();
  await expect(page.locator("#run-chart svg")).toBeVisible();
});
