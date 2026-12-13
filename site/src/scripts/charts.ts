// ECharts for every [data-chart] container: the design's 6-series palette double-encoded by
// colour, stroke and marker; evenly spaced concurrency levels; one metric per chart; an axis
// tooltip sorted best first with deltas against the baseline arm; no toolbox; redrawn when
// Starlight switches between light and dark.
import { LineChart } from "echarts/charts";
import { AriaComponent, GridComponent, LegendComponent, MarkLineComponent, TooltipComponent } from "echarts/components";
import * as echarts from "echarts/core";
import { LabelLayout } from "echarts/features";
import { SVGRenderer } from "echarts/renderers";
import type { ChartArm, ChartPoint, ChartSpec, Metric } from "../lib/chart-spec.ts";

echarts.use([
  LineChart,
  LabelLayout,
  AriaComponent,
  GridComponent,
  LegendComponent,
  MarkLineComponent,
  TooltipComponent,
  SVGRenderer,
]);

const STROKES: (string | number[])[] = ["solid", "solid", "dashed", "dotted", [8, 3, 2, 3], [4, 3]];
const SYMBOLS = ["circle", "rect", "triangle", "diamond", "emptyCircle", "emptyRect"];
const SIZES = [6, 6, 7, 7, 6, 6];
const MAX_LINES = 6;

type Plain = Exclude<Metric, "pareto" | "change">;

interface Def {
  axis: string;
  value: (p: ChartPoint) => number | null;
  text: (v: number) => string;
  lower: boolean;
}

const one = (v: number) => v.toLocaleString("en-US", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
const msText = (v: number) => Math.round(v).toLocaleString("en-US");
const DEFS: Record<Plain, Def> = {
  output: { axis: "Output tok/s, higher is better", value: (p) => p.output, text: one, lower: false },
  input: { axis: "Input tok/s, higher is better", value: (p) => p.input, text: one, lower: false },
  ttft: { axis: "TTFT ms, lower is better", value: (p) => p.ttft50, text: msText, lower: true },
  tpot: { axis: "TPOT p50 ms, lower is better", value: (p) => p.tpot, text: one, lower: true },
  latency: { axis: "Request latency p50 ms, lower is better", value: (p) => p.latency, text: msText, lower: true },
};

const css = (name: string) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const escape = (text: string) =>
  text.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c] ?? c);

function colours() {
  return {
    series: [1, 2, 3, 4, 5, 6].map((i) => css(`--chart-${i}`)),
    text: css("--lab-text"),
    secondary: css("--lab-secondary"),
    muted: css("--lab-muted"),
    border: css("--lab-border"),
    grid: css("--lab-grid"),
    surface: css("--lab-surface"),
    sans: css("--sl-font"),
    mono: css("--sl-font-mono"),
  };
}

const levelsOf = (arms: ChartArm[]) =>
  [...new Set(arms.flatMap((a) => a.points.map((p) => p.c)))].sort((a, b) => a - b);

function delta(value: number, base: number | null | undefined, lower: boolean): string {
  if (base === null || base === undefined || base === 0) return "";
  const change = ((value - base) / base) * 100;
  if (Math.abs(change) < 0.05) return "";
  const better = lower ? change < 0 : change > 0;
  return ` <span style="color:${css(better ? "--lab-good" : "--lab-bad")}">${change > 0 ? "+" : "−"}${one(Math.abs(change))}%</span>`;
}

function lineTooltip(spec: ChartSpec, metric: Plain, level: number): string {
  const def = DEFS[metric];
  const title = `<b>${escape(spec.levelName ?? "c=")}${level.toLocaleString("en-US")}</b>`;
  if (spec.arms.length === 1) {
    const p = spec.arms[0].points.find((q) => q.c === level);
    if (!p) return title;
    const row = (name: string, v: number | null, text: (v: number) => string) =>
      `<tr><td>${name}</td><td style="text-align:right;padding-left:12px">${v === null ? "—" : text(v)}</td></tr>`;
    return `${title}<table>${row("Output tok/s", p.output, one)}${row("Input tok/s", p.input, one)}${row("TTFT p50 ms", p.ttft50, msText)}${row("TTFT p95 ms", p.ttft95, msText)}${row("TPOT p50 ms", p.tpot, one)}${row("Latency p50 ms", p.latency, msText)}</table>`;
  }
  const base = spec.arms.find((a) => a.label === spec.baseline)?.points.find((p) => p.c === level);
  const rows = spec.arms
    .map((arm, i) => {
      const p = arm.points.find((q) => q.c === level);
      return { arm, i, v: p ? def.value(p) : null };
    })
    .filter((r): r is { arm: ChartArm; i: number; v: number } => r.v !== null)
    .sort((a, b) => (def.lower ? a.v - b.v : b.v - a.v));
  const swatch = (i: number) =>
    `<span style="display:inline-block;width:8px;height:8px;margin-right:6px;background:${colours().series[i % 6]}"></span>`;
  return `${title}<table>${rows
    .map(
      (r) =>
        `<tr><td>${swatch(r.i)}${escape(r.arm.label)}</td><td style="text-align:right;padding-left:12px">${def.text(r.v)}${r.arm.label === spec.baseline ? "" : delta(r.v, base ? def.value(base) : null, def.lower)}</td></tr>`,
    )
    .join("")}</table>`;
}

function option(spec: ChartSpec, metric: Metric, width: number) {
  const c = colours();
  const axisText = { color: c.secondary, fontFamily: c.mono, fontSize: 12 };
  const legendShown = spec.arms.length > 1 || metric === "ttft";
  const common = {
    animation: false,
    // ECharts writes a text description of the series into the container's aria-label.
    aria: { enabled: true },
    textStyle: { fontFamily: c.sans },
    color: c.series,
    legend: {
      type: "scroll" as const,
      top: 0,
      left: 0,
      // Long swatches tell solid from dashed; on a phone they shrink so four arms fit one row.
      itemWidth: width < 560 ? 22 : 32,
      itemGap: width < 560 ? 8 : 10,
      textStyle: { color: c.text, fontSize: 12 },
      pageTextStyle: { color: c.secondary },
      selected: Object.fromEntries(spec.arms.map((a, i) => [a.label, i < MAX_LINES])),
      show: legendShown,
    },
    // ECharts 6 keeps tick labels and axis names inside the box (outerBoundsContain: all).
    grid: {
      left: 4,
      right: 12,
      top: legendShown ? 36 : 12,
      bottom: 4,
      outerBoundsMode: "same" as const,
      outerBoundsContain: "all" as const,
    },
    tooltip: {
      backgroundColor: c.surface,
      borderColor: c.border,
      textStyle: { color: c.text, fontFamily: c.mono, fontSize: 12 },
      confine: true,
    },
  };
  const splitLine = { lineStyle: { color: c.grid, type: "dashed" as const } };
  const style = (i: number) => ({
    color: c.series[i % 6],
    symbol: SYMBOLS[i % 6],
    symbolSize: SIZES[i % 6],
    lineStyle: { width: 2, type: STROKES[i % 6] },
  });
  const yAxis = (name: string, min?: number) => ({
    type: "value" as const,
    name,
    nameLocation: "middle" as const,
    nameRotate: 90,
    nameGap: 44,
    nameTextStyle: axisText,
    axisLabel: axisText,
    splitLine,
    ...(min === undefined ? {} : { min }),
  });
  if (metric === "pareto") {
    return {
      ...common,
      tooltip: {
        ...common.tooltip,
        trigger: "item" as const,
        formatter: (p: { seriesName: string; data: number[] }) =>
          `<b>${escape(p.seriesName)}</b> · c=${p.data[2]}<br>Output ${one(p.data[1])} tok/s<br>TPOT p50 ${one(p.data[0])} ms`,
      },
      xAxis: {
        // A log axis gives the crowded low-TPOT points (single digits to 30 ms) room.
        type: "log" as const,
        logBase: 2,
        // A phone-width chart gets the short name, which still fits under the plot.
        name: width < 560 ? "TPOT ms (log), lower is better" : "TPOT p50 ms, log scale, lower is better",
        // Headroom so the last point's label stays inside the plot.
        max: (v: { max: number }) => v.max * 1.3,
        nameLocation: "middle" as const,
        nameGap: 26,
        nameTextStyle: axisText,
        axisLabel: axisText,
        splitLine: { show: false },
        axisLine: { lineStyle: { color: c.border } },
      },
      yAxis: {
        ...yAxis("Output tok/s, higher is better", 0),
        max: (v: { max: number }) => Math.ceil((v.max * 1.15) / 100) * 100,
      },
      series: spec.arms.map((arm, i) => ({
        name: arm.label,
        type: "line" as const,
        ...style(i),
        data: arm.points.filter((p) => p.tpot !== null && p.output !== null).map((p) => [p.tpot, p.output, p.c]),
        // Every point is labelled in its series' colour; ECharts drops a label that would
        // cover another one.
        label: {
          show: true,
          position: "top" as const,
          color: "inherit",
          fontSize: 11,
          fontFamily: c.mono,
          formatter: (p: { data: number[] }) => `c=${p.data[2]}`,
          // A little padding makes ECharts treat labels that nearly touch as overlapping.
          padding: [1, 2],
        },
        labelLayout: { hideOverlap: true },
        markLine:
          i === 0
            ? {
                silent: true,
                symbol: "none",
                lineStyle: { color: c.muted, type: "dashed" as const },
                // Unlabelled: a note under the chart says what the dashed lines are, since a
                // label on the line collides with the point labels around it.
                label: { show: false },
                data: [{ xAxis: 50 }, { xAxis: 100 }],
              }
            : undefined,
      })),
    };
  }
  const levels = levelsOf(spec.arms);
  const def = DEFS[metric === "change" ? "output" : metric];
  const base = spec.arms.find((a) => a.label === spec.baseline);
  const series = spec.arms.flatMap((arm, i) => {
    const values = (get: (p: ChartPoint) => number | null) =>
      levels.map((level) => {
        const p = arm.points.find((q) => q.c === level);
        return p ? get(p) : null;
      });
    // The change view: each arm's output against the baseline's at the same level, in %.
    const change = (p: ChartPoint) => {
      const b = base?.points.find((q) => q.c === p.c)?.output;
      return p.output === null || !b ? null : ((p.output - b) / b) * 100;
    };
    const main = {
      name: arm.label,
      type: "line" as const,
      ...style(i),
      connectNulls: false,
      data: values(metric === "change" ? change : def.value),
      markLine:
        i === 0 && spec.mark && (metric === "output" || metric === "change")
          ? {
              silent: true,
              symbol: "none",
              lineStyle: { color: c.muted, type: "dashed" as const },
              // Along the line, inside the plot.
              label: { color: c.secondary, formatter: spec.mark.text, position: "insideEndTop" as const, fontSize: 11 },
              data: [{ xAxis: String(spec.mark.level) }],
            }
          : undefined,
    };
    if (metric !== "ttft") return [main];
    return [
      // One arm: the legend names only the percentile; p95 gets a hollow marker and dashes.
      { ...main, name: spec.arms.length > 1 ? `${arm.label} p50` : "TTFT p50" },
      {
        ...main,
        name: spec.arms.length > 1 ? `${arm.label} p95` : "TTFT p95",
        ...style(i),
        lineStyle: { width: 2, type: "dashed" as const },
        symbol: "emptyTriangle",
        symbolSize: 8,
        data: values((p) => p.ttft95),
        markLine: undefined,
      },
    ];
  });
  return {
    ...common,
    tooltip: {
      ...common.tooltip,
      trigger: "axis" as const,
      formatter: (params: { dataIndex: number }[]) =>
        lineTooltip(spec, metric === "change" ? "output" : metric, levels[params[0]?.dataIndex ?? 0]),
    },
    xAxis: {
      type: "category" as const,
      data: levels.map(String),
      boundaryGap: false,
      name: "Concurrent requests (each step doubles)",
      nameLocation: "middle" as const,
      nameGap: 26,
      nameTextStyle: axisText,
      axisLabel: axisText,
      axisTick: { show: false },
      axisLine: { lineStyle: { color: c.border } },
    },
    yAxis:
      metric === "change"
        ? { ...yAxis("Output tok/s vs no speculation, %"), axisLabel: { ...axisText, formatter: "{value}%" } }
        : yAxis(def.axis, 0),
    series,
  };
}

const charts = new Map<HTMLElement, { chart: echarts.ECharts; spec: ChartSpec; metric: Metric }>();

interface Axis {
  scale: { type: string };
  getViewLabels(): { formattedLabel: string; tick: { value: number } }[];
  dataToCoord(value: number): number;
}
interface WithModel {
  getModel(): {
    getComponent(type: string): { coordinateSystem?: { getRect(): object }; axis?: Axis } | undefined;
  };
}

/** The tick labels ECharts drew on one axis, with their positions in px along the axis. */
function ticks(chart: echarts.ECharts, type: "xAxis" | "yAxis") {
  const axis = (chart as unknown as WithModel).getModel().getComponent(type)?.axis;
  if (!axis) return undefined;
  return {
    log: axis.scale.type === "log",
    labels: axis.getViewLabels().map((l) => ({ text: l.formattedLabel, at: axis.dataToCoord(l.tick.value) })),
  };
}

/** Draw SPEC into EL (again, when called twice), showing METRIC. */
export function draw(el: HTMLElement, spec: ChartSpec, metric: Metric = spec.metric): void {
  const entry = charts.get(el);
  const chart = entry?.chart ?? echarts.init(el, undefined, { renderer: "svg" });
  charts.set(el, { chart, spec, metric });
  const opt = option(spec, metric, el.clientWidth);
  chart.setOption(opt as echarts.EChartsCoreOption, true);
  // For the screenshot checks: the axis names, and the plot rectangle that labels must stay in.
  el.dataset.axisNames = JSON.stringify([opt.xAxis.name, opt.yAxis.name]);
  el.dataset.metric = metric;
  const rect = (chart as unknown as WithModel).getModel().getComponent("grid")?.coordinateSystem?.getRect();
  if (rect) el.dataset.plot = JSON.stringify(rect);
  el.dataset.ticks = JSON.stringify({ x: ticks(chart, "xAxis"), y: ticks(chart, "yAxis") });
}

function init(): void {
  for (const el of document.querySelectorAll<HTMLElement>("[data-chart]")) {
    const spec = JSON.parse(el.dataset.chart ?? "{}") as ChartSpec;
    draw(el, spec);
  }
  for (const group of document.querySelectorAll<HTMLElement>("[data-chart-tabs]")) {
    const el = document.getElementById(group.dataset.chartTabs ?? "");
    group.addEventListener("click", (event) => {
      const button = (event.target as HTMLElement).closest<HTMLButtonElement>("button[data-metric]");
      const entry = el ? charts.get(el) : undefined;
      if (!button || !el || !entry) return;
      for (const b of group.querySelectorAll("button")) b.setAttribute("aria-pressed", String(b === button));
      draw(el, entry.spec, button.dataset.metric as Metric);
    });
  }
  new MutationObserver(() => {
    for (const [el, { spec, metric }] of charts) draw(el, spec, metric);
  }).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  window.addEventListener("resize", () => {
    for (const { chart } of charts.values()) chart.resize();
  });
}

init();
