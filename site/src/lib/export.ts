// CSV downloads: one row per measured level, with the run's identifying fields.
import Papa from "papaparse";
import type { Run } from "./runs.ts";

export function csv(runs: Run[]): string {
  const rows = runs.flatMap((r) =>
    r.series.flatMap((s) =>
      [...s.short, ...s.context].map((p) => ({
        run: r.run,
        date: r.date,
        status: r.status,
        gpu: r.gpu.name,
        cards: r.gpu.cards,
        model: r.model,
        engine: r.engine.name,
        version: r.engine.version,
        speculative: r.speculative?.method ?? "",
        workload: r.workload?.name ?? "",
        series: s.label,
        stage: p.stage,
        concurrency: p.concurrency,
        output_tok_s: p.output_tok_s,
        input_tok_s: p.input_tok_s,
        ttft_p50_s: p.ttft_p50_s,
        ttft_p95_s: p.ttft_p95_s,
        tpot_p50_s: p.tpot_p50_s,
        latency_p50_s: p.latency_p50_s,
        completed: p.completed,
      })),
    ),
  );
  return `${Papa.unparse(rows, { newline: "\n" })}\n`;
}
