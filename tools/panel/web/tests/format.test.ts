import { expect, test } from "vitest";
import { kvSpec } from "../scripts/fixtures.mjs";
import { ACTION_GROUPS, ACTIONS } from "../src/lib/actions";
import { fmtElapsed, fmtNum, fmtPct, stripAnsi } from "../src/lib/format";
import { kvSpecToMarkdown, specAxis, specPoints, specRows } from "../src/lib/kv-spec";
import { countMatches, filterLog, lineJson, lineTag, parseLog } from "../src/lib/log-lines";

test("formats numbers, shares and elapsed time", () => {
  expect(fmtNum(1234567.891, 1)).toBe("1,234,567.9");
  expect(fmtNum(null)).toBe("not exported");
  expect(fmtNum(0)).toBe("0");
  expect(fmtPct(0.1234)).toBe("12.3%");
  expect(fmtElapsed(65_000)).toBe("01:05");
  expect(fmtElapsed(3_725_000)).toBe("1:02:05");
});

test("terminal colour codes are removed from plain text", () => {
  expect(stripAnsi("\u001b[1;32mREADY\u001b[0m [1/2]")).toBe("READY [1/2]");
});

test("the Markdown export has both required tables", () => {
  const lines = kvSpecToMarkdown(kvSpec(20001)).split("\n");
  expect(lines).toContain("## KV Cache Table (port 20001, node-1.example.invalid)");
  expect(lines).toContain(
    "| Tier | Backing | Capacity (KV tokens) | Live Used (KV tokens) | Footprint / Notes |",
  );
  expect(lines).toContain(
    "| L2 (Host Pinned) | SGLang hierarchical host pool | 4,000,000 | 2,600,000 (65.0%) | 60.00 GB per rank |",
  );
  expect(lines).toContain(
    "Prefill hit breakdown: `cache_hit_rate` 0.7425, `device_hit` 4,100,000, `host_hit` 2,200,000, `storage_hit` 1,100,000, `input` 2,600,000.",
  );
  expect(lines).toContain(
    "| Batch Size (#running-req) | Samples (n) | Mean accept_len | Mean accept_rate | Mean agg tok/s | Per-stream tok/s | Peak agg tok/s |",
  );
  expect(lines).toContain("| 8 | 330 | 2.79 | 0.597 | 431.7 | 54.0 | 470.3 |");
  expect(lines).toContain("| 64 * | 150 | 2.66 | 0.553 | 2,350.8 | 36.7 | 2,492.5 |");
});

test("an empty report exports without failing", () => {
  expect(kvSpecToMarkdown({ port: 20002 })).toContain("| L1 (HBM) | device (V4/unknown) |");
});

test("only milestone and frequent batch sizes are shown", () => {
  const sizes = specRows(kvSpec(20001)).map((row) => row.batch_size);
  expect(sizes).toEqual([1, 2, 4, 8, 16, 32, 64]);
  const row = { accept_len: 1, accept_rate: 1, mean_throughput: 3, peak_throughput: 3 };
  const rare = [{ ...row, batch_size: 3, samples: 0 }];
  expect(specRows({ port: 1, spec: { rows: rare } })).toEqual(rare);
});

test("every action appears once in the groups", () => {
  const grouped = ACTION_GROUPS.flatMap((group) => group.actions);
  expect(grouped.toSorted()).toEqual(Object.keys(ACTIONS).toSorted());
  expect(grouped).toHaveLength(16);
});

test("the batch-size axis runs from 1 to the decode ceiling, never just the measured range", () => {
  const report = kvSpec(20001);
  const two = (report.spec?.rows ?? []).filter((row) => row.batch_size <= 2);
  expect(specAxis({ ...report, spec: { ...report.spec, rows: two } }, two)).toEqual({
    max: 32,
    ticks: [1, 2, 4, 8, 16, 32],
    graphMax: 32,
  });
  // A measured batch beyond the CUDA graphs stretches the axis to include it.
  expect(specAxis(report, specRows(report)).max).toBe(64);
  // Without a graph ceiling, --max-running-requests bounds it; without either, the data does.
  expect(specAxis({ port: 1, spec: { max_running_requests: 48 } }, two).ticks).toEqual([
    1, 2, 4, 8, 16, 32, 48,
  ]);
  expect(specAxis({ port: 1 }, two).max).toBe(2);

  const points = specPoints(two, [1, 2, 4, 8]);
  expect(points.map((point) => [point.batch_size, point.accept_len])).toEqual([
    [1, 2.91],
    [2, 2.88],
    [4, null],
    [8, null],
  ]);
});

test("log lines are sorted into categories, severities and noise", () => {
  const lines = parseLog([
    "[x] Prefill batch, #new-seq: 2",
    "[x] Decode batch, #running-req: 12",
    '[x] "GET /v1/loads HTTP/1.1" 200',
    "[x] HEALTH_CHECK ok",
    '[x] "POST /v1/chat/completions HTTP/1.1" 200',
    "[x] transfer_engine_impl.cpp:512 MLA-DEDUP-TIMING",
    '[x] ReqTimeStats {"rid": "a", "queue_ms": 3}',
    "[x] WARNING queue is growing",
    "[x] ERROR KVTransferError: timed out",
    '  File "conn.py", line 210',
  ]);
  expect(lines.map(lineTag)).toEqual([
    "PRE",
    "DEC",
    "NOISE",
    "NOISE",
    "HTTP",
    "XFR",
    "REQ",
    "WRN",
    "ERR",
    "ERR",
  ]);
  const quiet = { categories: new Set<never>(), hideNoise: true, search: "" };
  expect(filterLog(lines, quiet)).toHaveLength(8);
  const transfer = filterLog(lines, { ...quiet, categories: new Set(["transfer" as const]) });
  expect(transfer.map((line) => line.number)).toEqual([6, 9]);
  expect(countMatches(lines, "batch")).toBe(2);
  expect(lineJson(lines[6]?.text ?? "")).toBe('{\n  "rid": "a",\n  "queue_ms": 3\n}');
  expect(lineJson("no json here")).toBeNull();
});
