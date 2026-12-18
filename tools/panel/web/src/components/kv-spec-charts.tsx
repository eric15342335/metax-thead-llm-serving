import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { fmtNum } from "../lib/format";
import type { KvSpecReport, SpecRow } from "../lib/kv-spec";

type Tokens = NonNullable<NonNullable<KvSpecReport["prefill"]>["effective_tokens"]>;

const SOURCES = [
  ["device_hit", "var(--series-1)"],
  ["host_hit", "var(--series-2)"],
  ["storage_hit", "var(--series-3)"],
  ["input", "var(--series-rest)"],
] as const;

const TOOLTIP = {
  contentStyle: {
    background: "var(--surface)",
    border: "1px solid var(--hairline)",
    borderRadius: 6,
    color: "var(--ink)",
    fontVariantNumeric: "tabular-nums",
  },
  itemStyle: { color: "var(--ink)" },
  isAnimationActive: false,
};

/** One stacked bar; the values listed under it are its legend and its table view. */
export function PrefillChart({ tokens }: { tokens: Tokens }) {
  return (
    <ResponsiveContainer width="100%" height={48}>
      <BarChart
        data={[tokens]}
        layout="vertical"
        margin={{ top: 0, right: 0, bottom: 0, left: 0 }}
        title="Prefill tokens by source"
      >
        <XAxis type="number" hide domain={[0, "dataMax"]} />
        <YAxis type="category" hide tickFormatter={() => ""} />
        <Tooltip
          {...TOOLTIP}
          cursor={false}
          labelFormatter={() => "Prefill tokens"}
          formatter={(value) => fmtNum(Number(value))}
        />
        {SOURCES.map(([source, color]) => (
          <Bar
            key={source}
            dataKey={source}
            stackId="tokens"
            fill={color}
            stroke="var(--canvas)"
            strokeWidth={2}
            barSize={24}
            isAnimationActive={false}
          />
        ))}
      </BarChart>
    </ResponsiveContainer>
  );
}

interface SpecLineProps {
  title: string;
  rows: SpecRow[];
  dataKey: "accept_len" | "mean_throughput";
  decimals: number;
}

function SpecLine({ title, rows, dataKey, decimals }: SpecLineProps) {
  const format = (value: unknown) => fmtNum(Number(value), decimals);
  return (
    <figure className="min-w-0 rounded-md border bg-surface p-3">
      <figcaption className="mb-2 text-muted">{title}</figcaption>
      <ResponsiveContainer width="100%" height={200}>
        <LineChart data={rows} margin={{ top: 4, right: 12, bottom: 0, left: 0 }} title={title}>
          <CartesianGrid vertical={false} stroke="var(--hairline)" />
          <XAxis
            dataKey="batch_size"
            tickLine={false}
            stroke="var(--hairline)"
            tick={{ fill: "var(--muted)" }}
          />
          <YAxis
            width={48}
            axisLine={false}
            tickLine={false}
            tick={{ fill: "var(--muted)" }}
            tickFormatter={(value) => fmtNum(Number(value), Number.isInteger(value) ? 0 : 1)}
          />
          <Tooltip
            {...TOOLTIP}
            cursor={{ stroke: "var(--muted)" }}
            labelFormatter={(size) => `Batch size ${size}`}
            formatter={(value) => format(value)}
          />
          <Line
            dataKey={dataKey}
            name={dataKey === "accept_len" ? "Mean accept_len" : "Mean agg tok/s"}
            stroke="var(--series-1)"
            strokeWidth={2}
            dot={{ r: 4, fill: "var(--series-1)", strokeWidth: 0 }}
            isAnimationActive={false}
          />
        </LineChart>
      </ResponsiveContainer>
    </figure>
  );
}

/** Two charts, because accepted length and throughput do not share a scale. */
export function SpecCharts({ rows }: { rows: SpecRow[] }) {
  const ordered = rows.toSorted((a, b) => a.batch_size - b.batch_size);
  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <SpecLine
        title="Mean accept_len by batch size"
        rows={ordered}
        dataKey="accept_len"
        decimals={2}
      />
      <SpecLine
        title="Mean agg tok/s by batch size"
        rows={ordered}
        dataKey="mean_throughput"
        decimals={1}
      />
    </div>
  );
}
