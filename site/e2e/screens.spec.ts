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

interface Round2 {
  firstChartLate: string[];
  weakComponents: string[];
  numbersNotRight: string[];
  headersCut: string[];
  labelsOutsidePlot: string[];
  labelsOffColour: string[];
}

// Runs in the page: the review-round-2 defects.
function round2(): Round2 {
  const shown = (el: Element) =>
    el.checkVisibility({ contentVisibilityAuto: true }) && el.getBoundingClientRect().width > 0;
  const rgb = (colour: string) => {
    const probe = document.createElement("span");
    probe.style.color = colour;
    document.body.append(probe);
    const out = getComputedStyle(probe).color;
    probe.remove();
    return out
      .match(/[\d.]+/g)!
      .slice(0, 3)
      .map(Number);
  };
  // WCAG relative luminance and contrast, for non-text UI components (axe checks text only).
  const lum = ([r, g, b]: number[]) =>
    [r, g, b]
      .map((v) => v / 255)
      .map((v) => (v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4))
      .reduce((sum, v, i) => sum + v * [0.2126, 0.7152, 0.0722][i], 0);
  const contrast = (a: string, b: string) => {
    const [hi, lo] = [lum(rgb(a)), lum(rgb(b))].sort((x, y) => y - x);
    return (hi + 0.05) / (lo + 0.05);
  };
  const css = (name: string) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const phone = innerWidth < 768;
  // 1. On a phone, the Results comparison chart starts within the first 844 px.
  const firstChartLate: string[] = [];
  const compare = document.getElementById("compare-chart");
  if (phone && compare && compare.getBoundingClientRect().top + scrollY > 844)
    firstChartLate.push(`#compare-chart at ${Math.round(compare.getBoundingClientRect().top + scrollY)} px`);
  // 2. Dark theme: 3:1 for the pressed tab's indicator, checkbox borders and chart gridlines.
  const weakComponents: string[] = [];
  if (document.documentElement.dataset.theme === "dark") {
    const canvas = css("--lab-canvas");
    for (const b of document.querySelectorAll<HTMLElement>('.tabs button[aria-pressed="true"]')) {
      if (!shown(b)) continue;
      const bar = getComputedStyle(b).boxShadow.match(/rgba?\([^)]*\)|#[0-9a-f]+/i)?.[0];
      const other = b.parentElement?.querySelector<HTMLElement>('button[aria-pressed="false"]');
      const behind = other ? getComputedStyle(other).backgroundColor : canvas;
      const ratio = bar ? contrast(bar, behind) : 0;
      if (ratio < 3) weakComponents.push(`pressed tab "${b.textContent?.trim()}" ${ratio.toFixed(2)}`);
    }
    for (const box of document.querySelectorAll<HTMLInputElement>('input[type="checkbox"]')) {
      if (!shown(box)) continue;
      const ratio = contrast(getComputedStyle(box).borderTopColor, canvas);
      if (ratio < 3) weakComponents.push(`checkbox border ${ratio.toFixed(2)}`);
      break;
    }
    if (document.querySelector(".chart")) {
      const ratio = contrast(css("--lab-grid"), canvas);
      if (ratio < 3) weakComponents.push(`chart gridlines ${ratio.toFixed(2)}`);
    }
  }
  // 3. Numeric cells right-aligned, desktop tables and phone cards alike.
  const numbersNotRight = [...document.querySelectorAll("main td.num")]
    .filter(
      (td) =>
        shown(td) &&
        getComputedStyle(td).textAlign !== "right" &&
        getComputedStyle(td).justifyContent !== "space-between",
    )
    .slice(0, 3)
    .map((td) => `"${td.textContent?.trim()}"`);
  // 4. No column header cut part-way by its scroll box.
  const headersCut: string[] = [];
  for (const th of document.querySelectorAll("main th")) {
    if (!shown(th)) continue;
    const box = th.closest(".scroll")?.getBoundingClientRect();
    const r = th.getBoundingClientRect();
    if (box && r.left < box.right - 1 && r.right > box.right + 1) headersCut.push(`"${th.textContent?.trim()}"`);
  }
  // 5. Data and reference labels inside the plot area; data labels in their series' colour.
  const labelsOutsidePlot: string[] = [];
  const labelsOffColour: string[] = [];
  const series = [1, 2, 3, 4, 5, 6].map((i) => rgb(css(`--chart-${i}`)).join(","));
  for (const chart of document.querySelectorAll<HTMLElement>(".chart")) {
    if (!shown(chart) || !chart.dataset.plot) continue;
    const plot = JSON.parse(chart.dataset.plot) as { x: number; y: number; width: number; height: number };
    const box = chart.getBoundingClientRect();
    for (const t of chart.querySelectorAll("svg text")) {
      const text = t.textContent ?? "";
      const data = /^c=\d+$/.test(text);
      const reference = /^TPOT \d+ ms$|leads from/.test(text);
      if (!(data || reference) || !shown(t)) continue;
      const r = t.getBoundingClientRect();
      if (
        r.left < box.left + plot.x - 1 ||
        r.right > box.left + plot.x + plot.width + 1 ||
        r.top < box.top + plot.y - 1 ||
        r.bottom > box.top + plot.y + plot.height + 1
      )
        labelsOutsidePlot.push(`#${chart.id} "${text}"`);
      if (data && !series.includes(rgb(getComputedStyle(t).fill).join(",")))
        labelsOffColour.push(`#${chart.id} "${text}"`);
    }
  }
  return { firstChartLate, weakComponents, numbersNotRight, headersCut, labelsOutsidePlot, labelsOffColour };
}

interface Round3 {
  longTickLabels: string[];
  unevenTicks: string[];
}

// Runs in the page: the review-round-3 axis defects, read from the tick labels ECharts drew
// (each chart records them, with their positions along the axis, in data-ticks).
function round3(): Round3 {
  const longTickLabels: string[] = [];
  const unevenTicks: string[] = [];
  // Significant digits: no sign, separators, units or leading zeros; trailing zeros of an
  // integer do not count ("21,000" has 2).
  const significant = (text: string) => {
    const digits = text.replace(/[^\d.]/g, "");
    const [whole, fraction = ""] = digits.split(".");
    const all = (whole + fraction).replace(/^0+/, "");
    return (fraction ? all : all.replace(/0+$/, "")).length;
  };
  for (const chart of document.querySelectorAll<HTMLElement>(".chart")) {
    if (!chart.dataset.ticks || !chart.checkVisibility()) continue;
    const ticks = JSON.parse(chart.dataset.ticks) as Record<string, { labels: { text: string; at: number }[] } | null>;
    for (const [axis, info] of Object.entries(ticks)) {
      if (!info) continue;
      for (const l of info.labels) if (significant(l.text) > 4) longTickLabels.push(`#${chart.id} ${axis} "${l.text}"`);
      const at = info.labels.map((l) => l.at).sort((a, b) => a - b);
      const gaps = at.slice(1).map((v, i) => v - at[i]);
      if (gaps.length > 1 && Math.max(...gaps) - Math.min(...gaps) > 1.5)
        unevenTicks.push(`#${chart.id} ${axis}: ${info.labels.map((l) => l.text).join(", ")}`);
    }
  }
  return { longTickLabels, unevenTicks };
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
  const checks2 = [
    "",
    "## Layout checks (review round 2 defects)",
    "",
    "First chart late: on phones, the Results comparison chart starts below 844 px. Weak components (dark theme): the pressed tab's indicator against the other tabs, checkbox borders and chart gridlines under 3:1. Numbers not right: numeric cells not right-aligned, desktop or phone card. Headers cut: a column header cut part-way by its scroll box. Labels outside plot: data or reference labels outside the plot area. Labels off colour: data labels not in their series' colour.",
    "",
    "| Page | Theme | Viewport | First chart late | Weak components | Numbers not right | Headers cut | Labels outside plot | Labels off colour |",
    "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
  ];
  const checks3 = [
    "",
    "## Axis checks (review round 3 defects)",
    "",
    "Long tick labels: an axis label with more than 4 significant digits. Uneven ticks: an axis whose tick labels are not evenly spaced (on a log axis, evenly spaced in log space, which is even in pixels).",
    "",
    "| Page | Theme | Viewport | Long tick labels | Uneven ticks |",
    "| --- | --- | --- | --- | --- |",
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
        // Taste rule 11: a page must not move under the reader as its scripts run.
        if (cls > 0.05) defects.push(`${name}-${theme}-${viewport}: CLS ${cls.toFixed(3)}`);
        const m = await page.evaluate(measure);
        const l = await page.evaluate(layout);
        const r2 = await page.evaluate(round2);
        const r3 = await page.evaluate(round3);
        const cell = (items: string[]) => (items.length ? `${items.length}: ${items.slice(0, 3).join("; ")}` : "0");
        checks.push(
          `| ${name} | ${theme} | ${viewport} | ${cell(l.clippedText)} | ${cell(l.labelsOutside)} | ${cell(l.labelOverlaps)} | ${cell(l.edgeSeparators)} | ${cell(l.axisNamesMissing)} |`,
        );
        checks2.push(
          `| ${name} | ${theme} | ${viewport} | ${cell(r2.firstChartLate)} | ${cell(r2.weakComponents)} | ${cell(r2.numbersNotRight)} | ${cell(r2.headersCut)} | ${cell(r2.labelsOutsidePlot)} | ${cell(r2.labelsOffColour)} |`,
        );
        checks3.push(`| ${name} | ${theme} | ${viewport} | ${cell(r3.longTickLabels)} | ${cell(r3.unevenTicks)} |`);
        defects.push(
          ...[...Object.values(l), ...Object.values(r2), ...Object.values(r3)]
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
  writeFileSync(join(out!, "measurements.md"), `${[...lines, ...checks, ...checks2, ...checks3].join("\n")}\n`);
  expect(noScript).toEqual([]);
  expect(defects).toEqual([]);
});
