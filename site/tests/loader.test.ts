// The loader against the repository's own runs: it must agree with results/index.json (which
// tools/results/index.py writes), and handle comparison, multi-arm, failed and README-only runs.
import { readFileSync, readdirSync, existsSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, test } from "vitest";
import {
  INDEX_POINT_KEYS,
  arms,
  commandBlocks,
  loadRun,
  mainSeries,
  readmeBody,
  runLinkTitles,
  settingsList,
  validate,
  type Run,
} from "../src/lib/runs.ts";
import { crossover, hasSweep, recommended } from "../src/lib/views.ts";

const ROOT = join(import.meta.dirname, "..", "..");
const RESULTS = join(ROOT, "results");
const schema = JSON.parse(readFileSync(join(ROOT, "tools/quality/run.schema.json"), "utf8"));
const load = (id: string): Run => {
  const loaded = loadRun(join(RESULTS, id), id, schema);
  if ("problems" in loaded) throw new Error(loaded.problems.join("\n"));
  return loaded.run;
};
const ids = readdirSync(RESULTS).filter((id) => existsSync(join(RESULTS, id, "run.yaml")));
const all = ids.map(load);
const byId = new Map(all.map((r) => [r.run, r]));

describe("parity with results/index.json", () => {
  const index = JSON.parse(readFileSync(join(RESULTS, "index.json"), "utf8")).runs as Run[];

  test("same runs", () => {
    expect(all.map((r) => r.run).sort()).toEqual(index.map((r) => r.run).sort());
  });

  test("same fields and points", () => {
    const pick = ({ serverInfo: _info, ...r }: Run) => ({
      ...r,
      series: r.series.map(({ output_cap: _cap, ...s }) => ({
        ...s,
        short: s.short.map((p) => Object.fromEntries(INDEX_POINT_KEYS.map((k) => [k, p[k as keyof typeof p]]))),
        context: s.context.map((p) => Object.fromEntries(INDEX_POINT_KEYS.map((k) => [k, p[k as keyof typeof p]]))),
      })),
    });
    for (const expected of index) expect(pick(byId.get(expected.run)!)).toEqual(expected);
  });
});

describe("run kinds", () => {
  test("a comparison charts its constituents, baseline first", () => {
    const lines = arms(byId.get("20261213-c550-glm-5.3-flash-spec-compare-4way")!, byId);
    expect(lines.map((a) => a.label)).toEqual(["none", "MTP", "DFlash2", "DSpark"]);
    expect(lines.every((a) => a.points.length === 7)).toBe(true);
  });

  test("a multi-arm run's main series is its longest sweep", () => {
    const run = byId.get("20261115-ppu-zw810-deepseek-v4-flash-0731-vllm")!;
    expect(run.series.length).toBeGreaterThan(5);
    expect(mainSeries(run)?.short.length).toBe(Math.max(...run.series.map((s) => s.short.length)));
    expect(arms(run, byId).length).toBe(run.series.filter((s) => s.short.length).length);
  });

  test("a failed run loads without data", () => {
    const run = byId.get("20261115-c550-minimax-h3-deployment")!;
    expect(run.status).toBe("failed");
    expect(hasSweep(run)).toBe(false);
  });

  test("a README-only run has notes and no series", () => {
    const run = byId.get("20261024-c550-host-microbenchmarks")!;
    expect(run.series).toEqual([]);
    expect(readmeBody(join(RESULTS, run.run))?.length).toBeGreaterThan(0);
  });

  test("the saved server-info.json gives parallelism and KV precision", () => {
    expect(byId.get("20261213-c550-glm-5.3-flash-mtp-b1-64")?.serverInfo).toMatchObject({
      tp_size: 8,
      ep_size: 1,
      kv_cache_dtype: "int8",
    });
  });

  test("a README's long command becomes a code block", () => {
    expect(commandBlocks("Measured with `lib/x.py` (manifest.json): `--a 1 --b 2`.\n")).toBe(
      "Measured with `lib/x.py` (manifest.json):\n\n```sh\nlib/x.py --a 1 --b 2\n```\n",
    );
  });

  test("bench_matrix's string arguments give the output cap", () => {
    expect(mainSeries(byId.get("20261213-c550-glm-5.3-flash-mtp-b1-64")!)?.output_cap).toBe(512);
  });
});

describe("validation", () => {
  test("reports missing keys, bad enums and a date that does not match the folder", () => {
    const problems = validate("20261213-x", { title: "x", date: "2026-12-12", kind: "guess" }, schema);
    expect(problems.join("\n")).toMatch(/required property 'gpu'/);
    expect(problems.join("\n")).toMatch(/kind must be equal to one of the allowed values/);
    expect(problems.join("\n")).toMatch(/does not match the folder name/);
  });

  test("refuses a series file outside the run folder", () => {
    const run = { ...byId.get("20261213-c550-glm-5.3-flash-mtp-b1-64")! } as Record<string, unknown>;
    delete run.run;
    run.series = [{ label: "x", format: "bench_matrix", file: "../other/manifest.json" }];
    expect(validate("20261213-c550-glm-5.3-flash-mtp-b1-64", run, schema).length).toBeGreaterThan(0);
  });
});

describe("views", () => {
  test("recommended setups list each arm with the levels it leads", () => {
    const short = recommended(all, byId).find((g) => g.comparison.workload?.name === "short")!;
    expect(short.leaders.map((l) => [l.label, l.levels])).toEqual([
      ["DFlash2", [1]],
      ["MTP", [2, 4, 8, 16]],
      ["none", [32, 64]],
    ]);
  });

  test("README settings become a list and run links read as titles", () => {
    expect(settingsList("Server settings (from `server-info.json`): `tp_size` 8, `context_length` 4096.\n")).toBe(
      "Server settings (from `server-info.json`):\n\n- `context_length`: 4096\n",
    );
    const titles = new Map([["20261213-x", "Run X"]]);
    expect(runLinkTitles("see [20261213-x](/results/20261213-x/).", titles)).toBe("see [Run X](/results/20261213-x/).");
  });

  test("crossover is the lowest level from which the baseline leads", () => {
    const p = (c: number, v: number) => ({ stage: "short", concurrency: c, output_tok_s: v }) as never;
    expect(crossover([p(1, 1), p(2, 5), p(4, 9)], [[p(1, 2), p(2, 4), p(4, 8)]])).toBe(2);
    expect(crossover([p(1, 1), p(2, 1)], [[p(1, 2), p(2, 2)]])).toBeUndefined();
  });
});
