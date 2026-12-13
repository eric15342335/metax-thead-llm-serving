// What a page hands its ECharts container: the arms and their points, the metric shown first,
// and an optional marked concurrency level. Shared by the pages (server) and charts.ts (client).
import type { Point } from "./runs.ts";

export interface ChartPoint {
  c: number;
  output: number | null;
  input: number | null;
  ttft50: number | null;
  ttft95: number | null;
  tpot: number | null;
  latency: number | null;
}

export interface ChartArm {
  label: string;
  points: ChartPoint[];
}

export type Metric = "pareto" | "change" | "output" | "ttft" | "tpot" | "latency" | "input";

export interface ChartSpec {
  arms: ChartArm[];
  metric: Metric;
  baseline?: string;
  mark?: { level: number; text: string };
  // Prefix of every value in the tooltip's title row, e.g. "c=" or "prompt ×".
  levelName?: string;
}

export const METRIC_LABELS: Record<Metric, string> = {
  pareto: "Pareto (Output tok/s vs TPOT)",
  change: "Change vs None (%)",
  output: "Output tok/s",
  ttft: "TTFT (p50 & p95)",
  tpot: "TPOT (p50)",
  latency: "Req Latency (p50)",
  input: "Input tok/s",
};

export function chartPoints(points: Point[]): ChartPoint[] {
  return points
    .filter((p) => typeof p.concurrency === "number")
    .map((p) => ({
      c: p.concurrency as number,
      output: p.output_tok_s,
      input: p.input_tok_s,
      ttft50: p.ttft_p50_s === null ? null : p.ttft_p50_s * 1000,
      ttft95: p.ttft_p95_s === null ? null : p.ttft_p95_s * 1000,
      tpot: p.tpot_p50_s === null ? null : p.tpot_p50_s * 1000,
      latency: p.latency_p50_s === null ? null : p.latency_p50_s * 1000,
    }));
}
