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

interface Layout {
  clippedText: string[];
  labelsOutside: string[];
  labelOverlaps: string[];
  edgeSeparators: string[];
  axisNamesMissing: string[];
}

// Runs in the page: the review-round-1 defects, so that they cannot come back unnoticed.
function layout(): Layout {
  const name = (el: Element) =>
    `${el.tagName.toLowerCase()}${el.id ? `#${el.id}` : ""}${[...el.classList]
      .slice(0, 2)
      .map((c) => `.${c}`)
      .join("")}`;
  const shown = (el: Element) =>
    el.checkVisibility({ contentVisibilityAuto: true }) && el.getBoundingClientRect().width > 0;
  // 1. Content wider than its box, cut off with no scroll cue (the .scroll fade sets --fade).
  const clippedText = [...document.querySelectorAll("main *")]
    // Screen-reader-only text (a 1px box) is clipped on purpose.
    .filter(
      (el) =>
        shown(el) &&
        el.getBoundingClientRect().width > 1 &&
        !el.closest(".chart") &&
        el.scrollWidth > el.clientWidth + 1,
    )
    .filter((el) => {
      const style = getComputedStyle(el);
      if (style.overflowX === "visible") return false;
      return !(parseFloat(style.getPropertyValue("--fade")) > 0);
    })
    .map((el) => `${name(el)} (${el.scrollWidth - el.clientWidth}px)`);
  // 2 and 3. Chart text inside its chart's box, and no two labels drawn over each other.
  const labelsOutside: string[] = [];
  const labelOverlaps: string[] = [];
  for (const chart of document.querySelectorAll<HTMLElement>(".chart")) {
    if (!shown(chart)) continue;
    const box = chart.getBoundingClientRect();
    const texts = [...chart.querySelectorAll("svg text")].filter((t) => (t.textContent ?? "").trim() && shown(t));
    const rects = texts.map((t) => t.getBoundingClientRect());
    texts.forEach((t, i) => {
      const r = rects[i];
      if (r.left < box.left - 1 || r.right > box.right + 1 || r.top < box.top - 1 || r.bottom > box.bottom + 1)
        labelsOutside.push(`#${chart.id} "${t.textContent}"`);
      for (let j = i + 1; j < texts.length; j += 1) {
        const q = rects[j];
        const w = Math.min(r.right, q.right) - Math.max(r.left, q.left);
        const h = Math.min(r.bottom, q.bottom) - Math.max(r.top, q.top);
        if (w > 1 && h > 1) labelOverlaps.push(`#${chart.id} "${t.textContent}" / "${texts[j].textContent}"`);
      }
    });
  }
  // 4. No line starts or ends with a separator: text middots by character position, and
  // the .seps lists' drawn separators by whether the wrapper clips them.
  const edgeSeparators: string[] = [];
  const walker = document.createTreeWalker(document.querySelector("main") ?? document.body, NodeFilter.SHOW_TEXT);
  for (let n = walker.nextNode(); n; n = walker.nextNode()) {
    const text = n.textContent ?? "";
    if (!text.includes("·") || !n.parentElement || !shown(n.parentElement) || n.parentElement.closest(".chart"))
      continue;
    const block = n.parentElement.closest("p, li, div, td, th, dd, dt, span") ?? n.parentElement;
    const range = document.createRange();
    const chars: { c: string; top: number; left: number }[] = [];
    const all = document.createTreeWalker(block, NodeFilter.SHOW_TEXT);
    for (let m = all.nextNode(); m; m = all.nextNode()) {
      const t = m.textContent ?? "";
      for (let k = 0; k < t.length; k += 1) {
        if (!t[k].trim()) continue;
        range.setStart(m, k);
        range.setEnd(m, k + 1);
        const r = range.getBoundingClientRect();
        if (r.width) chars.push({ c: t[k], top: Math.round(r.top), left: r.left });
      }
    }
    const byLine = new Map<number, typeof chars>();
    for (const ch of chars) byLine.set(ch.top, [...(byLine.get(ch.top) ?? []), ch]);
    for (const line of byLine.values()) {
      const sorted = line.sort((a, b) => a.left - b.left);
      if (sorted[0].c === "·" || sorted.at(-1)?.c === "·")
        edgeSeparators.push(`${name(block)} "${(block.textContent ?? "").trim().slice(0, 40)}"`);
    }
  }
  for (const wrap of document.querySelectorAll(".seps")) {
    if (!shown(wrap)) continue;
    const edge = wrap.getBoundingClientRect().left;
    // Text the wrapper cuts off on the left (it clips only the separators it should).
    const textWalker = document.createTreeWalker(wrap, NodeFilter.SHOW_TEXT);
    for (let t = textWalker.nextNode(); t; t = textWalker.nextNode()) {
      if (!(t.textContent ?? "").trim()) continue;
      const range = document.createRange();
      range.selectNodeContents(t);
      if ([...range.getClientRects()].some((r) => r.width > 0 && r.left < edge - 0.5))
        clippedText.push(`${name(wrap)} "${(t.textContent ?? "").trim().slice(0, 30)}" cut on the left`);
    }
    const items = [...wrap.querySelectorAll(":scope > ul > li")].filter(shown);
    for (const li of items) {
      const r = li.getBoundingClientRect();
      const lineStart = !items.some(
        (o) =>
          o !== li && Math.abs(o.getBoundingClientRect().top - r.top) < 4 && o.getBoundingClientRect().left < r.left,
      );
      if (lineStart && r.left >= edge - 0.5)
        edgeSeparators.push(`${name(wrap)} "${(li.textContent ?? "").trim().slice(0, 40)}"`);
    }
  }
  // 5. Every chart shows both axis names.
  const axisNamesMissing: string[] = [];
  for (const chart of document.querySelectorAll<HTMLElement>(".chart")) {
    if (!shown(chart)) continue;
    const names = JSON.parse(chart.dataset.axisNames ?? "[]") as string[];
    const drawn = [...chart.querySelectorAll("svg text")].map((t) => t.textContent);
    if (names.length !== 2) axisNamesMissing.push(`#${chart.id}: no axis names`);
    for (const axis of names)
      if (!axis || !drawn.includes(axis)) axisNamesMissing.push(`#${chart.id}: "${axis}" not drawn`);
  }
  return {
    clippedText,
    labelsOutside,
    labelOverlaps: [...new Set(labelOverlaps)],
    edgeSeparators: [...new Set(edgeSeparators)],
    axisNamesMissing,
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
  const checks = [
    "",
    "## Layout checks (review round 1 defects)",
    "",
    "Clipped: an element whose content is wider than its box, cut off with no scroll cue. Outside: chart text outside its chart's box. Overlaps: two chart labels drawn over each other. Edge separators: a line that starts or ends with a middot. Axis names: each chart's two axis names, drawn.",
    "",
    "| Page | Theme | Viewport | Clipped | Chart labels outside | Chart label overlaps | Edge separators | Axis names missing |",
    "| --- | --- | --- | --- | --- | --- | --- | --- |",
  ];
  const defects: string[] = [];
  for (const [name, path] of PAGES) {
    for (const theme of THEMES) {
      for (const [viewport, width, height] of VIEWPORTS) {
        const context = await browser.newContext({ viewport: { width, height }, colorScheme: theme });
        await context.addInitScript((t) => localStorage.setItem("starlight-theme", t), theme);
        const page = await context.newPage();
        await page.goto(path, { waitUntil: "networkidle" });
        const cls = await shift(page);
        const m = await page.evaluate(measure);
        const l = await page.evaluate(layout);
        const cell = (items: string[]) => (items.length ? `${items.length}: ${items.slice(0, 3).join("; ")}` : "0");
        checks.push(
          `| ${name} | ${theme} | ${viewport} | ${cell(l.clippedText)} | ${cell(l.labelsOutside)} | ${cell(l.labelOverlaps)} | ${cell(l.edgeSeparators)} | ${cell(l.axisNamesMissing)} |`,
        );
        defects.push(
          ...Object.values(l)
            .flat()
            .map((d) => `${name}-${theme}-${viewport}: ${d}`),
        );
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
  const noScript = ["968.4", "Run Metadata", "Per-Concurrency Results", "Long-Context Scaling"].filter(
    (t) => !html.includes(t),
  );
  lines.push(
    "",
    `Static HTML of the run page (no JavaScript) holds the c=64 output 968.4 and the metadata, per-concurrency and long-context sections: ${noScript.length ? `missing ${noScript.join(", ")}` : "yes"}.`,
  );
  writeFileSync(join(out!, "measurements.md"), `${[...lines, ...checks].join("\n")}\n`);
  expect(noScript).toEqual([]);
  expect(defects).toEqual([]);
});
