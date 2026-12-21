import { expect, test } from "vitest";
import { kvSpec } from "../scripts/fixtures.mjs";
import { ACTION_GROUPS, ACTIONS } from "../src/lib/actions";
import { fmtElapsed, fmtNum, fmtPct, stripAnsi } from "../src/lib/format";
import { kvSpecToMarkdown, specRows } from "../src/lib/kv-spec";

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
