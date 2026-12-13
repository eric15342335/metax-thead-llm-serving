// What the pages show, computed from runs: recommended setups, the crossover level, siblings.
import { arms, at, mainSeries, speculation, type Point, type Run } from "./runs.ts";

export const hasSweep = (run: Run): boolean => (mainSeries(run)?.short.length ?? 0) > 0;

export const newestFirst = (a: Run, b: Run): number => b.date.localeCompare(a.date) || b.run.localeCompare(a.run);

export interface Setup {
  run: Run;
  comparison: Run;
  method: string;
  note: string;
  points: Point[];
}

/** For each current comparison: the arm fastest at 1 client and the arm fastest at 64. */
export function recommended(all: Run[], byId: Map<string, Run>): Setup[] {
  const out: Setup[] = [];
  for (const comparison of all.filter((r) => r.status === "current" && r.kind === "comparison").sort(newestFirst)) {
    const parts = arms(comparison, byId).filter((a) => a.run !== comparison);
    if (parts.length < 2) continue;
    const best = (level: number) =>
      [...parts].sort(
        (a, b) => (at(b.points, level)?.output_tok_s ?? -1) - (at(a.points, level)?.output_tok_s ?? -1),
      )[0];
    const low = best(1);
    const high = best(64);
    const row = (arm: typeof low, note: string): Setup => ({
      run: arm.run,
      comparison,
      method: speculation(arm.run) ?? arm.label,
      note,
      points: arm.points,
    });
    out.push(...(low === high ? [row(low, "all c")] : [row(low, "low c"), row(high, "high c")]));
  }
  return out;
}

/** The lowest level from which BASELINE's output is at least every other arm's, at that
 * level and every higher one; undefined when it never leads. */
export function crossover(baseline: Point[], others: Point[][]): number | undefined {
  const levels = baseline.map((p) => p.concurrency).filter((c): c is number => typeof c === "number");
  let from: number | undefined;
  for (const level of [...levels].sort((a, b) => b - a)) {
    const mine = at(baseline, level)?.output_tok_s ?? null;
    const leads = mine !== null && others.every((pts) => (at(pts, level)?.output_tok_s ?? -Infinity) <= mine);
    if (!leads) break;
    from = level;
  }
  return from;
}

/** Runs of the same model on the same GPU, newest first, without RUN itself. */
export const siblings = (run: Run, all: Run[]): Run[] =>
  all.filter((r) => r !== run && r.model === run.model && r.gpu.name === run.gpu.name).sort(newestFirst);

/** The no-speculation run that matches RUN's GPU, model, engine and workload. */
export const baselineOf = (run: Run, all: Run[]): Run | undefined =>
  speculation(run) && speculation(run) !== "none"
    ? all.find(
        (r) =>
          speculation(r) === "none" &&
          r.model === run.model &&
          r.gpu.name === run.gpu.name &&
          r.gpu.cards === run.gpu.cards &&
          r.engine.version === run.engine.version &&
          r.workload?.name === run.workload?.name &&
          r.status === run.status,
      )
    : undefined;

/** Mean prompt tokens per request at the lowest short level, from the recorded totals. */
export function meanPrompt(points: Point[]): number | null {
  const p = points.find((q) => q.completed && q.prompt_tokens);
  return p?.completed && p.prompt_tokens ? Math.round(p.prompt_tokens / p.completed) : null;
}

/** Long-context points grouped by stage ("ctx-32000"), with the prompt length. */
export function contextStages(points: Point[]): { tokens: number | null; stage: string; points: Point[] }[] {
  const stages = new Map<string, Point[]>();
  for (const p of points) stages.set(p.stage, [...(stages.get(p.stage) ?? []), p]);
  return [...stages].map(([stage, pts]) => {
    const n = /^ctx-(\d+)$/.exec(stage);
    return { stage, tokens: n ? Number(n[1]) : null, points: pts };
  });
}
