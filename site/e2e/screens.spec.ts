// Screenshots for design reviews and the measurable taste rules (01-site-taste-rules), written
// to $SCREENS_DIR: <page>-<theme>-<viewport>.png and measurements.md. Skipped without it.
//   SCREENS_DIR=/abs/path bunx playwright test e2e/screens.spec.ts
import { writeFileSync } from "node:fs";
import { join } from "node:path";
import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";

const out = process.env.SCREENS_DIR;
const PAGES = [
  ["home", "/"],
  ["results", "/results/"],
  ["run", "/results/20261213-c550-glm-5.3-flash-mtp-b1-64/"],
] as const;
const VIEWPORTS = [
  ["desktop", 1440, 900],
  ["mobile", 390, 844],
] as const;
const THEMES = ["light", "dark"] as const;

interface Measure {
  firstContent: number;
  minFont: number;
  minFontText: string;
  overflowX: number;
  clipped: string[];
  emoji: number;
  radial: number;
  sidebarLinks: number;
  numericCells: number;
  numericNotTabular: number;
  numericNotRight: number;
  proseChars: number;
  toolbox: number;
}

// Runs in the page: every rule that can be read off the rendered DOM.
function measure(): Measure {
  const visible = (el: Element) => {
    const r = el.getBoundingClientRect();
    const s = getComputedStyle(el);
    return (
      r.width > 0 &&
      r.height > 0 &&
      s.visibility !== "hidden" &&
      s.display !== "none" &&
      Number(s.opacity) > 0 &&
      el.checkVisibility({ contentVisibilityAuto: true })
    );
  };
  const texts: Element[] = [];
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  for (let n = walker.nextNode(); n; n = walker.nextNode()) {
    const el = n.parentElement;
    if (el && n.textContent?.trim() && !el.closest("script,style,noscript,.sr-only,[hidden]") && visible(el))
      texts.push(el);
  }
  const unique = [...new Set(texts)];
  let minFont = 99;
  let minFontText = "";
  for (const el of unique) {
    const s = getComputedStyle(el);
    const size = parseFloat(s.fontSize);
    if (size < minFont) {
      minFont = size;
      minFontText = (el.textContent ?? "").trim().slice(0, 40);
    }
  }
  const content = [...document.querySelectorAll("main table.data, main .chart, main dl.grid")].find(visible);
  const scrollers = (el: Element) => {
    for (let e = el.parentElement; e; e = e.parentElement) {
      if (["auto", "scroll", "hidden"].includes(getComputedStyle(e).overflowX)) return true;
    }
    return false;
  };
  const clipped = [...document.querySelectorAll("main *")]
    .filter((el) => visible(el) && !scrollers(el) && el.getBoundingClientRect().right > innerWidth + 1)
    .slice(0, 5)
    .map((el) => `${el.tagName.toLowerCase()}.${[...el.classList].join(".")}`);
  const numeric = [...document.querySelectorAll("main td.num, main th.num")].filter(visible);
  const prose = [...document.querySelectorAll(".sl-markdown-content p")].filter(visible);
  const probe = document.createElement("span");
  probe.textContent = "0";
  document.body.append(probe);
  const ch = probe.getBoundingClientRect().width || 8;
  probe.remove();
  return {
    firstContent: content ? Math.round(content.getBoundingClientRect().top + scrollY) : -1,
    minFont,
    minFontText,
    overflowX: document.documentElement.scrollWidth - innerWidth,
    clipped,
    emoji: [...document.querySelectorAll("h1,h2,h3")].filter((h) =>
      /\p{Extended_Pictographic}/u.test(h.textContent ?? ""),
    ).length,
    radial: [...document.querySelectorAll("body *")].filter((e) =>
      getComputedStyle(e).backgroundImage.includes("radial-gradient"),
    ).length,
    sidebarLinks: [...document.querySelectorAll("nav.sidebar a, #starlight__sidebar a")].filter(visible).length,
    numericCells: numeric.length,
    numericNotTabular: numeric.filter((e) => !getComputedStyle(e).fontVariantNumeric.includes("tabular-nums")).length,
    numericNotRight: numeric.filter((e) => getComputedStyle(e).textAlign !== "right").length,
    proseChars: prose.length ? Math.round(Math.max(...prose.map((p) => p.getBoundingClientRect().width)) / ch) : 0,
    toolbox: document.querySelectorAll("[class*=toolbox]").length,
  };
}

async function shift(page: Page): Promise<number> {
  return page.evaluate(
    () =>
      new Promise<number>((resolve) => {
        let total = 0;
        new PerformanceObserver((list) => {
          for (const e of list.getEntries() as (PerformanceEntry & { value: number; hadRecentInput: boolean })[]) {
            if (!e.hadRecentInput) total += e.value;
          }
        }).observe({ type: "layout-shift", buffered: true });
        setTimeout(() => resolve(total), 500);
      }),
  );
}

test.skip(!out, "set SCREENS_DIR to write screenshots");

test("screenshots and measurements", async ({ browser, request }) => {
  test.setTimeout(300_000);
  const lines = [
    "# Site measurements",
    "",
    "Written by `site/e2e/screens.spec.ts`. First content: top of the first data table, chart or metadata grid, in px from the page top. Contrast and other accessibility failures: axe-core 4 (WCAG 2.2 A and AA rules) on the rendered page; contrast covers the HTML text, not the text inside the SVG charts.",
    "",
    "| Page | Theme | Viewport | First content px | Min font px | Contrast failures (axe) | Other axe violations | Overflow-x px | Clipped | Emoji in headings | Radial gradients | Sidebar links | Numeric cells (not tabular / not right) | Prose width ch | Toolbox | CLS |",
    "| --- | --- | --- | ---: | ---: | --- | --- | ---: | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |",
  ];
  for (const [name, path] of PAGES) {
    for (const theme of THEMES) {
      for (const [viewport, width, height] of VIEWPORTS) {
        const context = await browser.newContext({ viewport: { width, height }, colorScheme: theme });
        await context.addInitScript((t) => localStorage.setItem("starlight-theme", t), theme);
        const page = await context.newPage();
        await page.goto(path, { waitUntil: "networkidle" });
        const cls = await shift(page);
        const m = await page.evaluate(measure);
        // Contrast and the other WCAG checks come from axe-core, not from our own arithmetic.
        const axe = await new AxeBuilder({ page }).withTags(["wcag2a", "wcag2aa", "wcag21aa", "wcag22aa"]).analyze();
        const contrast = axe.violations.find((v) => v.id === "color-contrast")?.nodes ?? [];
        const others = axe.violations
          .filter((v) => v.id !== "color-contrast")
          .map((v) => `${v.id} (${v.nodes.length})`);
        await page.screenshot({ path: join(out!, `${name}-${theme}-${viewport}.png`), fullPage: true });
        lines.push(
          `| ${name} | ${theme} | ${viewport} ${width}x${height} | ${m.firstContent} | ${m.minFont} ("${m.minFontText}") | ${
            contrast.length
              ? `${contrast.length}: ${contrast
                  .slice(0, 4)
                  .map((n) => n.target.join(" "))
                  .join("; ")}`
              : "0"
          } | ${others.join(", ") || "none"} | ${m.overflowX} | ${m.clipped.join(", ") || "none"} | ${m.emoji} | ${m.radial} | ${viewport === "desktop" ? m.sidebarLinks : "n/a (menu)"} | ${m.numericCells} (${m.numericNotTabular} / ${m.numericNotRight}) | ${m.proseChars || "n/a"} | ${m.toolbox} | ${cls.toFixed(3)} |`,
        );
        await context.close();
      }
    }
  }
  // Rule 7: the numbers are in the static HTML, before any script runs.
  const html = await (await request.get(PAGES[2][1])).text();
  const noScript = ["968.4", "Run Metadata", "Summary (c=1 / c=8 / c=64)", "Per-Concurrency Results"].filter(
    (t) => !html.includes(t),
  );
  lines.push(
    "",
    `Static HTML of the run page (no JavaScript) holds the c=64 output 968.4 and the metadata, summary and per-concurrency sections: ${noScript.length ? `missing ${noScript.join(", ")}` : "yes"}.`,
  );
  writeFileSync(join(out!, "measurements.md"), `${lines.join("\n")}\n`);
  expect(noScript).toEqual([]);
});
