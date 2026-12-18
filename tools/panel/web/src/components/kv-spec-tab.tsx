import { useQuery } from "@tanstack/react-query";
import type { ColumnDef } from "@tanstack/react-table";
import { lazy, Suspense, useMemo } from "react";
import { api } from "../lib/api";
import { copyText } from "../lib/clipboard";
import { cn } from "../lib/cn";
import { fmtNum, fmtPct } from "../lib/format";
import {
  KV_HEADERS,
  type KvSpecReport,
  kvRows,
  kvSpecToMarkdown,
  perStream,
  prefillStats,
  SPEC_HEADERS,
  type SpecRow,
  specCells,
  specConfig,
  specRows,
} from "../lib/kv-spec";
import { Button } from "./button";
import { DataTable, NUM, TD, TH } from "./data-table";
import { Notice } from "./status";

const PrefillChart = lazy(() =>
  import("./kv-spec-charts").then((charts) => ({ default: charts.PrefillChart })),
);
const SpecCharts = lazy(() =>
  import("./kv-spec-charts").then((charts) => ({ default: charts.SpecCharts })),
);

const SPEC_VALUES: ((row: SpecRow) => number | null)[] = [
  (row) => row.batch_size,
  (row) => row.samples,
  (row) => row.accept_len,
  (row) => row.accept_rate,
  (row) => row.mean_throughput,
  perStream,
  (row) => row.peak_throughput,
];

const SPEC_COLUMNS: ColumnDef<SpecRow>[] = SPEC_HEADERS.map((header, index) => ({
  id: header,
  header,
  accessorFn: (row) => SPEC_VALUES[index]?.(row) ?? undefined,
  sortUndefined: "last",
  cell: ({ row }) => specCells(row.original)[index],
}));

const SWATCHES: Record<string, string> = {
  device_hit: "bg-(--series-1)",
  host_hit: "bg-(--series-2)",
  storage_hit: "bg-(--series-3)",
  input: "bg-(--series-rest)",
};

function Stats({ stats }: { stats: [name: string, value: string][] }) {
  return (
    <dl className="flex flex-wrap gap-x-6 gap-y-2">
      {stats.map(([name, value]) => (
        <div key={name}>
          <dt className="flex items-center gap-1.5 font-mono text-muted text-xs">
            {SWATCHES[name] && (
              <span aria-hidden="true" className={cn("size-2 rounded-xs", SWATCHES[name])} />
            )}
            {name}
          </dt>
          <dd className="font-medium tabular-nums">{value}</dd>
        </div>
      ))}
    </dl>
  );
}

function KvTable({ report }: { report: KvSpecReport }) {
  return (
    <div className="overflow-x-auto rounded-md border bg-surface">
      <table aria-label="KV cache" className="w-full border-collapse">
        <thead>
          <tr className="border-b">
            {KV_HEADERS.map((header, index) => (
              <th key={header} scope="col" className={cn(TH, isKvNumber(index) && NUM)}>
                {header}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {kvRows(report).map(([tier, ...cells]) => (
            <tr key={tier} className="border-b last:border-0">
              <th scope="row" className={cn(TD, "text-left font-medium")}>
                {tier}
              </th>
              {cells.map((cell, index) => (
                <td key={KV_HEADERS[index + 1]} className={cn(TD, isKvNumber(index + 1) && NUM)}>
                  {cell}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function isKvNumber(column: number) {
  return column === 2 || column === 3;
}

export function KvSpecTab({ port }: { port: number }) {
  const query = useQuery({
    queryKey: ["kv-spec", port],
    queryFn: () => api<KvSpecReport>(`/api/kv-spec?port=${port}`),
  });
  const problem = query.error?.message ?? query.data?.error;
  const report = problem ? undefined : query.data;
  return (
    <div className="grid grid-cols-1 gap-8">
      <div className="flex flex-wrap items-center gap-2">
        <p className="mr-auto text-muted">
          {report
            ? `${report.model || "Unknown model"}, read ${report.collected_utc || "just now"}`
            : ""}
          {query.isPending && "Reading the metrics and the newest log"}
        </p>
        <Button disabled={query.isFetching} onClick={() => void query.refetch()}>
          {query.isFetching ? "Refreshing" : "Refresh"}
        </Button>
        <Button
          disabled={!report}
          onClick={() => report && void copyText(kvSpecToMarkdown(report), "Markdown")}
        >
          Copy Markdown
        </Button>
      </div>
      {problem && <Notice>{`The report could not be read: ${problem}`}</Notice>}
      {report && <Report report={report} />}
    </div>
  );
}

function Report({ report }: { report: KvSpecReport }) {
  const rows = useMemo(() => specRows(report), [report]);
  const { prefill, spec } = report;
  const tokens = prefill?.effective_tokens;
  const launchArgs = Object.entries(spec?.launch_args ?? {});
  return (
    <>
      <section className="grid grid-cols-1 gap-3">
        <h2 className="font-semibold text-sm">KV cache</h2>
        <KvTable report={report} />
        <h3 className="mt-2 font-semibold">Prefill tokens by source</h3>
        {tokens && (
          <Suspense fallback={<div className="h-12" />}>
            <PrefillChart tokens={tokens} />
          </Suspense>
        )}
        <Stats stats={prefillStats(report)} />
        <p className="text-muted tabular-nums">
          Effective hit rate {fmtPct(tokens?.hit_rate)} of {fmtNum(tokens?.total)} tokens. The log
          shows {fmtNum(prefill?.cached_tokens)} cached and {fmtNum(prefill?.new_tokens)} new tokens
          in {fmtNum(prefill?.batches)} prefill batches.
        </p>
      </section>
      <section className="grid grid-cols-1 gap-3">
        <h2 className="font-semibold text-sm">Speculative decoding</h2>
        <Stats stats={specConfig(report)} />
        <DataTable
          label="Speculative decoding"
          columns={SPEC_COLUMNS}
          rows={rows}
          numeric={[...SPEC_HEADERS]}
          empty="The current log has no decode batches yet."
        />
        {rows.some((row) => !row.in_cuda_graph) && (
          <p className="text-muted">* This batch size has no captured CUDA graph.</p>
        )}
        {launchArgs.length > 0 && (
          <p className="break-words text-muted">
            Launch arguments:{" "}
            <span className="font-mono text-xs">
              {launchArgs.map(([name, value]) => `${name} ${value}`).join(", ")}
            </span>
          </p>
        )}
        {rows.length > 0 && (
          <Suspense fallback={<div className="h-56" />}>
            <SpecCharts rows={rows} />
          </Suspense>
        )}
      </section>
    </>
  );
}
