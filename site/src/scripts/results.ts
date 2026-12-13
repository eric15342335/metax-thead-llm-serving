// Results index: filters, sorting, CSV export and the comparison chart, all kept in the URL.
// Every row is in the static HTML; this script only hides, orders and charts them.
import Papa from "papaparse";
import type { ChartPoint, Metric } from "../lib/chart-spec.ts";
import { draw } from "./charts.ts";

interface RunData {
  title: string;
  date: string;
  model: string;
  hardware: string;
  stack: string;
  spec: string | null;
  specLabel: string | null;
  workload: string | null;
  points: ChartPoint[];
}

const MAX = 6;
const root = document.querySelector<HTMLElement>(".results")!;
const data = JSON.parse(document.getElementById("chart-data")!.textContent ?? "{}") as Record<string, RunData>;
const form = root.querySelector<HTMLFormElement>("[data-filters]")!;
const rows = [...root.querySelectorAll<HTMLTableRowElement>("tbody tr[data-id]")];
const tbody = rows[0]?.parentElement;
const chartEl = document.getElementById("compare-chart")!;
const messageEl = root.querySelector<HTMLElement>("[data-message]")!;
const query = form.elements.namedItem("q") as HTMLInputElement;
const FACETS = ["hw", "model", "engine", "spec", "work", "kind"] as const;

const params = new URLSearchParams(location.search);
let status = params.get("status") ?? "current";
let view = (params.get("view") as Metric | null) ?? null;
let sort = params.get("sort") ?? "";
let selected: string[] = (params.get("select") ?? root.dataset.cohort ?? "").split(",").filter((id) => id in data);
query.value = params.get("q") ?? "";
for (const key of FACETS) (form.elements.namedItem(key) as HTMLSelectElement).value = params.get(key) ?? "";

const facetValue = (key: string) => (form.elements.namedItem(key) as HTMLSelectElement).value;

/** Whether ROW passes the filters, leaving out facet EXCEPT (to see what that facet could show). */
function visible(row: HTMLTableRowElement, except?: string): boolean {
  const d = row.dataset;
  if (status === "current" && d.status !== "current") return false;
  if (status === "historical" && d.status !== "current" && d.status !== "historical") return false;
  const q = query.value.trim().toLowerCase();
  if (q && !d.search?.includes(q)) return false;
  return FACETS.every((key) => key === except || !facetValue(key) || d[key] === facetValue(key));
}

/** Hide a facet that would not change the list: one value (or none) among the rows the
 * other filters leave. An active facet always stays. */
function facets(): void {
  for (const key of FACETS) {
    const select = form.elements.namedItem(key) as HTMLSelectElement;
    const values = new Set(rows.filter((r) => visible(r, key)).map((r) => r.dataset[key] ?? ""));
    values.delete("");
    (select.closest("label") as HTMLElement).hidden = !select.value && values.size <= 1;
  }
}

function writeUrl(): void {
  const next = new URLSearchParams();
  if (status !== "current") next.set("status", status);
  if (query.value) next.set("q", query.value);
  for (const key of FACETS) if (facetValue(key)) next.set(key, facetValue(key));
  if (selected.length) next.set("select", selected.join(","));
  if (view) next.set("view", view);
  if (sort) next.set("sort", sort);
  history.replaceState(null, "", `${location.pathname}${next.size ? `?${next}` : ""}`);
}

function filter(): void {
  let shown = 0;
  for (const row of rows) {
    row.hidden = !visible(row);
    if (!row.hidden) shown += 1;
  }
  root.querySelector<HTMLElement>("[data-none]")!.hidden = shown > 0;
  // The summary line counts the rows on screen, not the whole collection.
  const showing = rows.filter((r) => !r.hidden);
  root.querySelector("[data-showing]")!.textContent = `Showing ${shown} of ${rows.length} runs`;
  for (const li of root.querySelectorAll<HTMLElement>("[data-gpu-count]")) {
    const gpu = li.dataset.gpuCount ?? "";
    const n = showing.filter((r) => r.dataset.hw?.startsWith(`${gpu}|`)).length;
    li.textContent = `${n} ${gpu === "c550" ? "C550" : "PPU-ZW810"}`;
    li.hidden = n === 0;
  }
  const dates = showing.map((r) => r.dataset.date ?? "").sort();
  const range = root.querySelector<HTMLElement>("[data-range]")!;
  range.textContent = !dates.length ? "" : dates[0] === dates.at(-1) ? dates[0] : `${dates[0]} to ${dates.at(-1)}`;
  range.hidden = !dates.length;
  const changed = status !== "current" || query.value !== "" || FACETS.some((k) => facetValue(k));
  // The phone drawer's summary names the active facets, so they show while it is closed.
  const active = FACETS.filter((k) => facetValue(k)).map((k) => {
    const select = form.elements.namedItem(k) as HTMLSelectElement;
    return select.selectedOptions[0]?.textContent ?? k;
  });
  root.querySelector("[data-filter-summary]")!.textContent = active.length
    ? `Filters (${active.length} active): ${active.join(", ")}`
    : "Filters: none active";
  for (const b of root.querySelectorAll<HTMLElement>(".filters [data-reset]")) b.hidden = !changed;
  for (const b of root.querySelectorAll("[data-status-tabs] button")) {
    b.setAttribute("aria-pressed", String((b as HTMLElement).dataset.status === status));
  }
}

function order(): void {
  if (!sort || !tbody) return;
  const key = sort.replace(/^-/, "");
  const sign = sort.startsWith("-") ? 1 : -1;
  const value = (row: HTMLTableRowElement) =>
    key === "date" ? (row.dataset.date ?? "") : Number(row.dataset[key] || Number.NEGATIVE_INFINITY);
  const sorted = [...rows].sort((a, b) => {
    const x = value(a);
    const y = value(b);
    return (x < y ? -1 : x > y ? 1 : 0) * sign;
  });
  for (const row of sorted) tbody.insertBefore(row, root.querySelector("[data-none]"));
  for (const th of root.querySelectorAll<HTMLElement>("th:has([data-sort])")) {
    const mine = th.querySelector<HTMLElement>("[data-sort]")?.dataset.sort === key;
    th.setAttribute("aria-sort", mine ? (sign > 0 ? "ascending" : "descending") : "none");
  }
}

function shared(field: keyof RunData, runs: RunData[]): string | undefined {
  const values = new Set(runs.map((r) => String(r[field] ?? "not recorded")));
  return values.size === 1 ? [...values][0] : undefined;
}

function chart(): void {
  for (const row of rows) {
    const box = row.querySelector<HTMLInputElement>("input[type=checkbox]");
    if (box) box.checked = selected.includes(row.dataset.id ?? "");
    row.querySelector(".swatch")?.removeAttribute("style");
  }
  root.querySelector("[data-count]")!.textContent = String(selected.length);
  const runs = selected.map((id) => data[id]);
  const contract = root.querySelector<HTMLElement>("[data-contract]")!;
  root.querySelector<HTMLElement>("[data-presets]")!.hidden = runs.length > 0;
  const mode: Metric = view ?? (runs.length > 1 ? "pareto" : "output");
  for (const b of root.querySelectorAll("[data-views] button")) {
    b.setAttribute("aria-pressed", String((b as HTMLElement).dataset.view === mode));
  }
  // Comma-free inline lists: each item an <li>, the separators drawn by the .seps CSS.
  const list = (el: HTMLElement, items: string[]) => {
    const ul = document.createElement("ul");
    ul.append(...items.map((text) => Object.assign(document.createElement("li"), { textContent: text })));
    el.replaceChildren(ul);
  };
  const show = (text: string, warn = false) => {
    chartEl.hidden = true;
    messageEl.hidden = false;
    messageEl.classList.toggle("warn", warn);
    messageEl.textContent = text;
  };
  if (!runs.length) {
    list(contract, ["No runs selected"]);
    show("Select 1 to 6 benchmark runs below to plot concurrency curves, or load a preset.");
    return;
  }
  const models = [...new Set(runs.map((r) => r.model))];
  const loads = [...new Set(runs.map((r) => r.workload ?? "not recorded"))];
  if (models.length > 1 || loads.length > 1) {
    list(contract, [`Comparing ${runs.length} runs`]);
    show(
      `Incompatible comparison: selected runs mix different models or workloads (${models.join(" vs ")}${loads.length > 1 ? `; ${loads.join(" vs ")}` : ""}). Keep runs of one model and one workload to plot them.`,
      true,
    );
    return;
  }
  const fields: [keyof RunData, string][] = [
    ["model", "Model"],
    ["hardware", "Hardware"],
    ["stack", "Engine"],
    ["workload", "Workload"],
    ["specLabel", "Speculation"],
  ];
  // The header says what the runs share; the legend says what differs.
  const same = fields.filter(([f]) => shared(f, runs) !== undefined);
  list(contract, [
    `${runs.length} run${runs.length > 1 ? "s" : ""}`,
    ...same.map(([f, name]) => `${name}: ${shared(f, runs)}`),
  ]);
  const specs = runs.map((r) => r.spec);
  const bySpec = specs.every((s) => s) && new Set(specs).size === specs.length;
  const METHODS = ["none", "MTP", "DFlash2", "DSpark"];
  const rank = (r: RunData) => (bySpec ? METHODS.indexOf(r.spec ?? "") + 1 || METHODS.length + 1 : 0);
  const sorted = selected.map((id) => ({ id, r: data[id] })).sort((a, b) => rank(a.r) - rank(b.r));
  const arms = sorted.map(({ r }) => ({
    label: bySpec ? (r.specLabel as string) : `${r.date} ${r.title}`,
    points: r.points,
  }));
  // Each plotted row gets a swatch in its curve's colour (the chart's palette order).
  for (const row of rows) {
    const swatch = row.querySelector<HTMLElement>(".swatch");
    const i = sorted.findIndex((s) => s.id === row.dataset.id);
    if (swatch && i >= 0) swatch.style.background = `var(--chart-${(i % 6) + 1})`;
  }
  chartEl.hidden = false;
  messageEl.hidden = true;
  draw(chartEl, { arms, metric: mode, baseline: arms.find((a) => a.label === "None")?.label ?? arms[0].label });
}

function update(): void {
  filter();
  facets();
  order();
  chart();
  writeUrl();
}

form.addEventListener("input", update);
root.querySelector("[data-status-tabs]")!.addEventListener("click", (event) => {
  const b = (event.target as HTMLElement).closest<HTMLElement>("button[data-status]");
  if (b) {
    status = b.dataset.status ?? "current";
    update();
  }
});
root.querySelector("[data-views]")!.addEventListener("click", (event) => {
  const b = (event.target as HTMLElement).closest<HTMLElement>("button[data-view]");
  if (b) {
    view = b.dataset.view as Metric;
    update();
  }
});
root.addEventListener("click", (event) => {
  const target = event.target as HTMLElement;
  if (target.closest("[data-reset]")) {
    status = "current";
    form.reset();
    update();
  } else if (target.closest("[data-include]")) {
    status = "all";
    update();
  } else if (target.closest("[data-clear]")) {
    selected = [];
    update();
  } else if (target.closest("[data-preset]")) {
    selected = (target.closest<HTMLElement>("[data-preset]")!.dataset.preset ?? "")
      .split(",")
      .filter((id) => id in data);
    update();
  } else if (target.closest("[data-sort]")) {
    const key = target.closest<HTMLElement>("[data-sort]")!.dataset.sort ?? "";
    sort = sort === key ? `-${key}` : key;
    update();
  } else if (target.closest("[data-export]")) {
    const fields = ["id", "date", "status", "kind", "hw", "model", "engine", "spec", "work", "c1", "c8", "c64"];
    const text = Papa.unparse(
      {
        fields: [
          "run",
          "date",
          "status",
          "kind",
          "hardware",
          "model",
          "engine",
          "speculative",
          "workload",
          "c1_tok_s",
          "c8_tok_s",
          "c64_tok_s",
        ],
        data: rows.filter((r) => !r.hidden).map((r) => fields.map((f) => r.dataset[f] ?? "")),
      },
      { newline: "\n" },
    );
    const blob = new Blob([`${text}\n`], { type: "text/csv" });
    const a = Object.assign(document.createElement("a"), {
      href: URL.createObjectURL(blob),
      download: "runs-filtered.csv",
    });
    a.click();
    URL.revokeObjectURL(a.href);
  }
});
for (const row of rows) {
  row.querySelector<HTMLInputElement>("input[type=checkbox]")?.addEventListener("change", (event) => {
    const id = row.dataset.id ?? "";
    const box = event.target as HTMLInputElement;
    const notice = root.querySelector<HTMLElement>("[data-notice]")!;
    notice.textContent = "";
    if (box.checked && selected.length >= MAX) {
      box.checked = false;
      notice.textContent = "Maximum 6 runs per chart. Uncheck one run to add another.";
      return;
    }
    selected = box.checked ? [...selected, id] : selected.filter((s) => s !== id);
    update();
  });
}
update();
