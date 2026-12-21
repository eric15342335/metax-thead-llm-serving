import type { CSSProperties } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { fmtNum } from "../lib/format";
import type { SpecRow } from "../lib/kv-spec";
import { type KvSpecReport, perStream, type SpecPoint, specAxis, specPoints } from "../lib/kv-spec";

type Tokens = NonNullable<NonNullable<KvSpecReport["prefill"]>["effective_tokens"]>;

export const SOURCES = [
  ["device_hit", "var(--tier-1)"],
  ["host_hit", "var(--tier-2)"],
  ["storage_hit", "var(--tier-3)"],
  ["input", "var(--tier-miss)"],
] as const;

const PANEL: CSSProperties = {
  background: "var(--glass-strong)",
  backdropFilter: "blur(20px) saturate(160%)",
  border: "1px solid var(--hairline-strong)",
  borderRadius: 0,
  boxShadow: "inset 0 1px 0 var(--specular), 0 16px 40px -20px var(--shadow)",
  color: "var(--ink)",
  fontSize: "0.8125rem",
  fontVariantNumeric: "tabular-nums",
  padding: "8px 10px",
};

// In rem, so the axes follow the panel's text size.
const TICK = { fill: "var(--muted)", fontSize: "0.75rem" };

/** One stacked bar; the values listed under it are its legend and its table view. */
export function PrefillChart({ tokens }: { tokens: Tokens }) {
  return (
    <ResponsiveContainer width="100%" height={40}>
      <BarChart
        data={[tokens]}
        layout="vertical"
        margin={{ top: 0, right: 0, bottom: 0, left: 0 }}
        title="Prefill tokens by source"
      >
        <XAxis type="number" hide domain={[0, "dataMax"]} />
        <YAxis type="category" hide tickFormatter={() => ""} />
        <Tooltip
          contentStyle={PANEL}
          itemStyle={{ color: "var(--ink)" }}
          isAnimationActive={false}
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
            barSize={28}
            isAnimationActive={false}
          />
        ))}
      </BarChart>
    </ResponsiveContainer>
  );
}

interface DotProps {
  cx?: number | null;
  cy?: number | null;
  index?: number;
  payload?: SpecPoint;
}

/** Square marks: filled inside the CUDA graphs, hollow outside, so the shape carries it too. */
function squareDot(size: number) {
  return ({ cx, cy, index, payload }: DotProps) => {
    if (cx == null || cy == null || !payload?.row) return <g key={`gap-${index}`} />;
    const eager = payload.row.in_cuda_graph === false;
    return (
      <rect
        key={`dot-${index}`}
        x={cx - size / 2}
        y={cy - size / 2}
        width={size}
        height={size}
        fill={eager ? "var(--canvas)" : "var(--line)"}
        stroke="var(--line)"
        strokeWidth={2}
      />
    );
  };
}

function SpecTip({ point }: { point: SpecPoint | undefined }) {
  if (!point) return null;
  const { row } = point;
  if (!row)
    return (
      <div style={PANEL}>
        <p className="font-semibold">Batch size {point.batch_size}</p>
        <p className="text-muted">Not measured in the newest log</p>
      </div>
    );
  const facts: [string, string][] = [
    ["Samples (n)", fmtNum(row.samples)],
    ["Mean accept_len", fmtNum(row.accept_len, 2)],
    ["Mean accept_rate", fmtNum(row.accept_rate, 3)],
    ["Mean agg tok/s", fmtNum(row.mean_throughput, 1)],
    ["Per-stream tok/s", fmtNum(perStream(row), 1)],
    ["Peak agg tok/s", fmtNum(row.peak_throughput, 1)],
  ];
  return (
    <div style={PANEL}>
      <p className="mb-1 font-semibold">
        Batch size {row.batch_size}
        {row.in_cuda_graph === false && (
          <span className="font-normal text-warn"> (no CUDA graph)</span>
        )}
      </p>
      <dl className="grid grid-cols-[auto_auto] gap-x-4 gap-y-0.5">
        {facts.map(([name, value]) => (
          <div key={name} className="contents">
            <dt className="text-muted">{name}</dt>
            <dd className="text-right font-mono">{value}</dd>
          </div>
        ))}
      </dl>
    </div>
  );
}

interface SpecLineProps {
  title: string;
  points: SpecPoint[];
  dataKey: "accept_len" | "mean_throughput";
  decimals: number;
  axis: ReturnType<typeof specAxis>;
  floor: number;
}

function SpecLine({ title, points, dataKey, decimals, axis, floor }: SpecLineProps) {
  const { max, ticks, graphMax } = axis;
  return (
    <figure className="glass min-w-0 p-4">
      <figcaption className="mb-3 grid gap-0.5">
        <span className="font-semibold">{title}</span>
        <span className="text-muted text-xs">
          Batch size 1 to {max} on a log scale. Filled square: CUDA graph. Hollow: none. Gap: not
          measured.
        </span>
      </figcaption>
      <ResponsiveContainer width="100%" height={220}>
        <LineChart data={points} margin={{ top: 16, right: 16, bottom: 4, left: 0 }} title={title}>
          <CartesianGrid vertical={false} stroke="var(--hairline)" />
          <XAxis
            dataKey="batch_size"
            type="number"
            scale="log"
            domain={[1, max]}
            ticks={ticks}
            padding={{ left: 10, right: 10 }}
            tickLine={{ stroke: "var(--hairline-strong)" }}
            axisLine={{ stroke: "var(--hairline-strong)" }}
            tick={TICK}
          />
          <YAxis
            width={56}
            domain={[floor, "auto"]}
            axisLine={false}
            tickLine={false}
            tick={TICK}
            tickFormatter={(value) => fmtNum(Number(value), Number.isInteger(value) ? 0 : 1)}
          />
          {graphMax !== null && graphMax < max && (
            <ReferenceLine
              x={graphMax}
              stroke="var(--warn-mark)"
              strokeDasharray="4 3"
              label={{
                value: `CUDA graph max ${graphMax}`,
                position: "insideTopRight",
                fill: "var(--muted)",
                fontSize: "0.75rem",
              }}
            />
          )}
          <Tooltip
            isAnimationActive={false}
            cursor={{ stroke: "var(--hairline-strong)", strokeDasharray: "3 3" }}
            content={({ active, payload }) =>
              active ? <SpecTip point={payload?.[0]?.payload as SpecPoint | undefined} /> : null
            }
          />
          <Line
            dataKey={dataKey}
            name={title}
            stroke="var(--line)"
            strokeWidth={2}
            dot={squareDot(8)}
            activeDot={squareDot(12)}
            isAnimationActive={false}
          />
        </LineChart>
      </ResponsiveContainer>
      <p className="sr-only">
        {points
          .filter((point) => point.row)
          .map((point) => `Batch size ${point.batch_size}: ${fmtNum(point[dataKey], decimals)}`)
          .join(". ")}
      </p>
    </figure>
  );
}

/** Two charts, because accepted length and throughput do not share a scale. */
export function SpecCharts({ report, rows }: { report: KvSpecReport; rows: SpecRow[] }) {
  const axis = specAxis(report, rows);
  const points = specPoints(rows, axis.ticks);
  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <SpecLine
        title="Mean accept_len by batch size"
        points={points}
        dataKey="accept_len"
        decimals={2}
        axis={axis}
        floor={1}
      />
      <SpecLine
        title="Mean agg tok/s by batch size"
        points={points}
        dataKey="mean_throughput"
        decimals={1}
        axis={axis}
        floor={0}
      />
    </div>
  );
}
