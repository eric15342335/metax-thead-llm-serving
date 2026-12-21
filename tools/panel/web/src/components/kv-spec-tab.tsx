import { useQuery } from "@tanstack/react-query";
import type { ColumnDef } from "@tanstack/react-table";
import { ClipboardCopy, RefreshCw } from "lucide-react";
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
  cell: ({ row }) => <span className="font-mono">{specCells(row.original)[index]}</span>,
}));

const SWATCHES: Record<string, string> = {
  device_hit: "bg-(--tier-1)",
  host_hit: "bg-(--tier-2)",
  storage_hit: "bg-(--tier-3)",
  input: "bg-(--tier-miss)",
};

function Stats({ label, stats }: { label: string; stats: [name: string, value: string][] }) {
  return (
    <dl aria-label={label} className="flex flex-wrap gap-px bg-hairline">
      {stats.map(([name, value]) => (
        <div key={name} className="min-w-36 flex-1 bg-glass-strong px-3 py-2">
          <dt className="flex items-center gap-1.5 font-mono text-muted text-xs">
            {SWATCHES[name] && (
              <span aria-hidden="true" className={cn("size-2.5 shrink-0", SWATCHES[name])} />
            )}
            {name}
          </dt>
          <dd className="font-medium font-mono text-base">{value}</dd>
        </div>
      ))}
    </dl>
  );
}

/** Tier, the two token counts, then free text that wraps instead of being cut. */
const KV_CELL = ["whitespace-nowrap", "min-w-32", "", "", "min-w-56"];

function KvTable({ report }: { report: KvSpecReport }) {
  return (
    // A scroll region with nothing focusable inside must take focus itself, or keys cannot scroll it.
    // biome-ignore lint/a11y/noNoninteractiveTabindex: WCAG 2.1.1, see the comment above.
    <section aria-label="KV cache table" tabIndex={0} className="glass overflow-x-auto">
      <table aria-label="KV cache" className="w-full border-collapse">
        <thead className="border-hairline-strong border-b bg-subtle">
          <tr>
            {KV_HEADERS.map((header, index) => (
              <th key={header} scope="col" className={cn(TH, isKvNumber(index) && NUM)}>
                {header}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {kvRows(report).map(([tier, ...cells]) => (
            <tr key={tier} className="border-hairline border-b align-top last:border-0">
              <th scope="row" className={cn(TD, "text-left align-top font-semibold")}>
                {tier}
              </th>
              {cells.map((cell, index) => (
                <td
                  key={KV_HEADERS[index + 1]}
                  title={cell}
                  className={cn(
                    TD,
                    "align-top",
                    isKvNumber(index + 1)
                      ? cn(NUM, "whitespace-normal font-mono")
                      : cn("whitespace-normal [overflow-wrap:anywhere]", KV_CELL[index + 1]),
                    index + 1 === 4 && "font-mono text-xs leading-5",
                  )}
                >
                  {cell}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </section>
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
        <p
          aria-live="polite"
          className="mr-auto font-mono text-muted text-xs [overflow-wrap:anywhere]"
        >
          {report
            ? `${report.model || "Unknown model"}, read ${report.collected_utc || "just now"}`
            : ""}
          {query.isPending && "Reading the metrics and the newest log"}
        </p>
        <Button disabled={query.isFetching} onClick={() => void query.refetch()}>
          <RefreshCw
            aria-hidden="true"
            className={query.isFetching ? "size-4 animate-spin" : "size-4"}
          />
          {query.isFetching ? "Refreshing" : "Refresh"}
        </Button>
        <Button
          disabled={!report}
          onClick={() => report && void copyText(kvSpecToMarkdown(report), "Markdown")}
        >
          <ClipboardCopy aria-hidden="true" className="size-4" />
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
      <section aria-labelledby="kv-title" className="grid grid-cols-1 gap-3">
        <h2 id="kv-title" className="font-semibold text-base">
          KV cache
        </h2>
        <KvTable report={report} />
        <div className="glass grid gap-3 p-4">
          <h3 className="font-semibold">Prefill tokens by source</h3>
          {tokens && (
            <Suspense fallback={<div className="h-10" />}>
              <PrefillChart tokens={tokens} />
            </Suspense>
          )}
          <Stats label="Prefill hit breakdown" stats={prefillStats(report)} />
          <p className="text-muted">
            Effective hit rate {fmtPct(tokens?.hit_rate)} of {fmtNum(tokens?.total)} tokens. The log
            shows {fmtNum(prefill?.cached_tokens)} cached and {fmtNum(prefill?.new_tokens)} new
            tokens in {fmtNum(prefill?.batches)} prefill batches.
          </p>
        </div>
      </section>
      <section aria-labelledby="spec-title" className="grid grid-cols-1 gap-3">
        <h2 id="spec-title" className="font-semibold text-base">
          Speculative decoding
        </h2>
        <Stats label="Active config" stats={specConfig(report)} />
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
          <p className="text-muted [overflow-wrap:anywhere]">
            Launch arguments:{" "}
            <span className="font-mono text-ink text-xs">
              {launchArgs.map(([name, value]) => `${name} ${value}`).join(", ")}
            </span>
          </p>
        )}
        {rows.length > 0 && (
          <Suspense fallback={<div className="h-72" />}>
            <SpecCharts report={report} rows={rows} />
          </Suspense>
        )}
      </section>
    </>
  );
}
