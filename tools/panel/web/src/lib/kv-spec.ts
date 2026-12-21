import { fmtNum, fmtPct, NOT_EXPORTED } from "./format";

type Num = number | null;

export interface SpecRow {
  batch_size: number;
  samples: number;
  accept_len: Num;
  accept_rate: Num;
  mean_throughput: number;
  peak_throughput: Num;
  in_cuda_graph?: boolean;
}

export interface KvSpecReport {
  port: number;
  host?: string | null;
  model?: string | null;
  collected_utc?: string | null;
  error?: string | null;
  l1?: {
    pools?: { dtype: string; tokens: number; size_gb: number }[] | null;
    max_total_num_tokens?: Num;
    max_total_num_tokens_swa?: Num;
    used_tokens?: Num;
    memory_gb?: Num;
    token_usage?: Num;
  } | null;
  l2?: {
    total_tokens?: Num;
    tokens?: Num;
    used_tokens?: Num;
    host_gb?: Num;
    v4_paged_pools?: { name: string; gb_per_rank: number }[] | null;
    v4_tp_ranks?: Num;
    v4_host_gb_total?: Num;
    v4_host_gb_per_rank?: Num;
  } | null;
  l3?: {
    shared_gib?: Num;
    shm_dir?: string | null;
    shm_bytes?: Num;
    config?: {
      max_kv_gb: number;
      extra_shared_gb: number;
      rank_local_gb: number;
      workers: number;
    } | null;
  } | null;
  prefill?: {
    cache_hit_rate_gauge?: Num;
    cached_tokens?: Num;
    new_tokens?: Num;
    batches?: Num;
    effective_tokens?: {
      device_hit?: Num;
      host_hit?: Num;
      storage_hit?: Num;
      input?: Num;
      total?: Num;
      hit_rate?: Num;
    } | null;
  } | null;
  live?: { running_reqs?: Num; queue_reqs?: Num } | null;
  spec?: {
    num_steps?: Num;
    num_draft_tokens?: Num;
    verify_calls_total?: Num;
    max_cuda_graph_bs?: Num;
    max_running_requests?: Num;
    launch_args?: Record<string, string | number> | null;
    rows?: SpecRow[] | null;
  } | null;
}

export const KV_HEADERS = [
  "Tier",
  "Backing",
  "Capacity (KV tokens)",
  "Live Used (KV tokens)",
  "Footprint / Notes",
] as const;

export const SPEC_HEADERS = [
  "Batch Size (#running-req)",
  "Samples (n)",
  "Mean accept_len",
  "Mean accept_rate",
  "Mean agg tok/s",
  "Per-stream tok/s",
  "Peak agg tok/s",
] as const;

const MILESTONES = new Set([1, 2, 4, 8, 16, 32, 64]);

export function perStream(row: SpecRow) {
  return row.batch_size ? row.mean_throughput / row.batch_size : 0;
}

/** Text of every column, in SPEC_HEADERS order. `*` marks a batch size outside the CUDA graphs. */
export function specCells(row: SpecRow) {
  return [
    `${row.batch_size}${row.in_cuda_graph ? "" : " *"}`,
    fmtNum(row.samples),
    fmtNum(row.accept_len, 2),
    fmtNum(row.accept_rate, 3),
    fmtNum(row.mean_throughput, 1),
    fmtNum(perStream(row), 1),
    fmtNum(row.peak_throughput, 1),
  ];
}

/** Milestone batch sizes plus any with at least 5% of the samples; all rows if none qualify. */
export function specRows(report: KvSpecReport) {
  const rows = report.spec?.rows ?? [];
  const total = rows.reduce((sum, row) => sum + (row.samples || 0), 0);
  const shown = rows.filter(
    (row) => MILESTONES.has(row.batch_size) || (total > 0 && row.samples / total >= 0.05),
  );
  return shown.length ? shown : rows;
}

/**
 * The batch-size axis runs from 1 to the server's decode ceiling (the largest CUDA graph, else
 * --max-running-requests), or further if the log measured a bigger batch. Ticks are powers of
 * two plus the end, so a log with only BS 1 and 2 still shows how far the axis could go.
 */
export function specAxis(report: KvSpecReport, rows: SpecRow[]) {
  const measured = Math.max(1, ...rows.map((row) => row.batch_size));
  const ceiling = report.spec?.max_cuda_graph_bs ?? report.spec?.max_running_requests ?? measured;
  const max = Math.max(1, ceiling, measured);
  const ticks: number[] = [];
  for (let size = 1; size < max; size *= 2) ticks.push(size);
  ticks.push(max);
  return { max, ticks, graphMax: report.spec?.max_cuda_graph_bs ?? null };
}

export interface SpecPoint {
  batch_size: number;
  /** Null for a tick the log never measured: the line breaks there instead of guessing. */
  row: SpecRow | null;
  accept_len: Num;
  mean_throughput: Num;
}

/** Measured rows plus an empty point on every unmeasured tick, sorted by batch size. */
export function specPoints(rows: SpecRow[], ticks: number[]): SpecPoint[] {
  const measured = new Map(rows.map((row) => [row.batch_size, row]));
  const sizes = [...new Set([...ticks, ...measured.keys()])].toSorted((a, b) => a - b);
  return sizes.map((size) => {
    const row = measured.get(size) ?? null;
    return {
      batch_size: size,
      row,
      accept_len: row?.accept_len ?? null,
      mean_throughput: row?.mean_throughput ?? null,
    };
  });
}

function l1Row({ l1 }: KvSpecReport) {
  const pools = l1?.pools ?? [];
  const full = l1?.max_total_num_tokens ?? null;
  const swa = l1?.max_total_num_tokens_swa ?? null;
  const capacity: string[] = [];
  if (pools[0]) capacity.push(`${fmtNum(pools[0].tokens)} per rank`);
  else if (full !== null) capacity.push(`${fmtNum(full)} full`);
  if (swa !== null) capacity.push(`${fmtNum(swa)} SWA`);
  const memory = l1?.memory_gb ?? null;
  let notes = NOT_EXPORTED;
  if (pools.length)
    notes = `${pools.map((p) => `${fmtNum(p.size_gb, 2)} GB`).join(" + ")} per rank`;
  else if (memory !== null)
    notes = `${fmtNum(memory, 2)} GB reported; usage ${fmtPct(l1?.token_usage)}`;
  return [
    "L1 (HBM)",
    `device (${pools[0]?.dtype ?? "V4/unknown"})`,
    capacity.join(" / ") || NOT_EXPORTED,
    fmtNum(l1?.used_tokens),
    notes,
  ];
}

function l2Row({ l2 }: KvSpecReport) {
  const capacity = l2?.total_tokens ?? l2?.tokens;
  const used = l2?.used_tokens ?? null;
  const share = capacity && used !== null ? ` (${fmtPct(used / capacity)})` : "";
  const pools = l2?.v4_paged_pools ?? [];
  const hostGb = l2?.host_gb ?? null;
  let notes = NOT_EXPORTED;
  if (pools.length) {
    const ranks = l2?.v4_tp_ranks ? `${l2.v4_tp_ranks} ranks` : "per rank";
    const total = l2?.v4_host_gb_total
      ? ` (${fmtNum(l2.v4_host_gb_total, 2)} GB total across ${ranks})`
      : "";
    const list = pools.map((p) => `${p.name} ${fmtNum(p.gb_per_rank, 2)} GB`).join(", ");
    notes = `${fmtNum(l2?.v4_host_gb_per_rank, 2)} GB/rank${total}: ${list}`;
  } else if (hostGb !== null) notes = `${fmtNum(hostGb, 2)} GB per rank`;
  return [
    "L2 (Host Pinned)",
    "SGLang hierarchical host pool",
    fmtNum(capacity),
    `${fmtNum(used)}${share}`,
    notes,
  ];
}

function l3Row({ l3 }: KvSpecReport) {
  const config = l3?.config;
  const shared = l3?.shared_gib ?? null;
  const resident = l3?.shm_bytes ?? null;
  return [
    "L3 (SharedRAMHiCache /dev/shm)",
    l3?.shm_dir || "disabled",
    shared === null ? NOT_EXPORTED : `${fmtNum(shared, 1)} GiB shared registered`,
    resident === null ? NOT_EXPORTED : `${(resident / 1024 ** 3).toFixed(1)} GiB resident`,
    config
      ? `max_kv_gb=${config.max_kv_gb}, extra_shared_gb=${config.extra_shared_gb}, rank_local_gb=${config.rank_local_gb}, workers=${config.workers}`
      : "No SharedRAMHiCache pool in newest log",
  ];
}

/** The KV cache table, one string per column in KV_HEADERS order. */
export function kvRows(report: KvSpecReport) {
  const { live } = report;
  return [
    l1Row(report),
    l2Row(report),
    l3Row(report),
    [
      "Total Pool",
      "L1 + L2 + L3",
      "not exported (L3 sized in GiB)",
      "-",
      `Running ${fmtNum(live?.running_reqs)}, queued ${fmtNum(live?.queue_reqs)}`,
    ],
  ];
}

type Stat = [name: string, value: string];

export function prefillStats(report: KvSpecReport): Stat[] {
  const tokens = report.prefill?.effective_tokens;
  return [
    ["cache_hit_rate", fmtNum(report.prefill?.cache_hit_rate_gauge, 4)],
    ["device_hit", fmtNum(tokens?.device_hit)],
    ["host_hit", fmtNum(tokens?.host_hit)],
    ["storage_hit", fmtNum(tokens?.storage_hit)],
    ["input", fmtNum(tokens?.input)],
  ];
}

export function specConfig({ spec }: KvSpecReport): Stat[] {
  return [
    ["spec_num_steps", fmtNum(spec?.num_steps)],
    ["spec_num_draft_tokens", fmtNum(spec?.num_draft_tokens)],
    ["spec_verify_calls_total", fmtNum(spec?.verify_calls_total)],
  ];
}

function markdownTable(headers: readonly string[], rows: string[][]) {
  return [headers, headers.map(() => "---"), ...rows].map((cells) => `| ${cells.join(" | ")} |`);
}

function inlineStats(stats: Stat[]) {
  return stats.map(([name, value]) => `\`${name}\` ${value}`).join(", ");
}

export function kvSpecToMarkdown(report: KvSpecReport) {
  const where = `port ${report.port}, ${report.host || ""}`;
  return [
    `## KV Cache Table (${where})`,
    "",
    ...markdownTable(KV_HEADERS, kvRows(report)),
    "",
    `Prefill hit breakdown: ${inlineStats(prefillStats(report))}.`,
    "",
    `## Speculative Decoding Table (${where})`,
    "",
    `Active config: ${inlineStats(specConfig(report))}.`,
    "",
    ...markdownTable(SPEC_HEADERS, specRows(report).map(specCells)),
  ].join("\n");
}
