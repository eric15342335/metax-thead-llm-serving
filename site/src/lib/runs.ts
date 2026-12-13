// Runs from results/*/run.yaml and their bench_matrix data, in the same normalized form that
// tools/results/index.py writes to results/index.json (the parity test holds the two together).
// Pure functions only: the Astro loader in loader.ts does the file system walk.
import { existsSync, readFileSync } from "node:fs";
import { join, normalize, sep } from "node:path";
import { Ajv2020, type ValidateFunction } from "ajv/dist/2020.js";
import { parse } from "yaml";

export interface Point {
  stage: string;
  concurrency: number | string;
  output_tok_s: number | null;
  input_tok_s: number | null;
  ttft_p50_s: number | null;
  ttft_p95_s: number | null;
  tpot_p50_s: number | null;
  latency_p50_s: number | null;
  // Not in index.json: requests that finished, and their prompt tokens.
  completed: number | null;
  prompt_tokens: number | null;
}

export interface Series {
  label: string;
  format: string;
  file: string;
  short: Point[];
  context: Point[];
  error?: string;
  // Not in index.json: the manifest's generation cap of the short stage.
  output_cap?: number | null;
}

export interface Run {
  run: string;
  title: string;
  date: string;
  gpu: { name: string; cards: number | string };
  model: string;
  engine: { name: string; version: string };
  kind: string;
  status: string;
  source: { tool: string; arguments?: string; tool_commit?: string };
  series: Series[];
  speculative?: { method?: string; [key: string]: unknown };
  workload?: { name?: string; [key: string]: unknown };
  constituents?: string[];
  superseded_by?: string;
  charts?: string[];
  // Not in index.json: settings from the run's saved SGLang server-info.json.
  serverInfo?: Record<string, unknown>;
  [key: string]: unknown;
}

// index.py's POINT_FIELDS, then the two extra fields.
const POINT_FIELDS: Record<string, string> = {
  output_tok_s: "output_tokens_per_second",
  input_tok_s: "input_tokens_per_second",
  ttft_p50_s: "first_generated_text_p50_seconds",
  ttft_p95_s: "first_generated_text_p95_seconds",
  tpot_p50_s: "estimated_tpot_p50_seconds",
  latency_p50_s: "request_latency_p50_seconds",
  completed: "completed",
  prompt_tokens: "prompt_tokens",
};
export const INDEX_POINT_KEYS = [
  "stage",
  "concurrency",
  "output_tok_s",
  "input_tok_s",
  "ttft_p50_s",
  "ttft_p95_s",
  "tpot_p50_s",
  "latency_p50_s",
];

type Json = Record<string, unknown>;

const isDigits = (text: string): boolean => /^\d+$/.test(text);

/** bench_matrix manifest.json -> short-prompt and long-context points, kept apart. */
function points(folder: string, series: Json): Omit<Series, "label" | "format" | "file"> {
  const name = String(series.file ?? "");
  const file = join(folder, name);
  if (normalize(name).split(sep).includes("..") || !existsSync(file)) {
    return { short: [], context: [], error: `no data file ${String(series.file)}` };
  }
  const manifest = JSON.parse(readFileSync(file, "utf8")) as Json;
  const stages = (manifest.stages ?? {}) as Record<string, Record<string, Json>>;
  const out: Omit<Series, "label" | "format" | "file"> = { short: [], context: [] };
  for (const [stage, levels] of Object.entries(stages)) {
    const kind = stage === "short" ? "short" : "context";
    const ordered = Object.entries(levels).sort(
      ([a], [b]) => (isDigits(a) ? Number(a) : 0) - (isDigits(b) ? Number(b) : 0),
    );
    for (const [level, values] of ordered) {
      const point: Json = { stage, concurrency: isDigits(level) ? Number(level) : level };
      for (const [key, field] of Object.entries(POINT_FIELDS)) {
        point[key] = (values[field] as number | undefined) ?? null;
      }
      out[kind].push(point as unknown as Point);
    }
  }
  const args = (manifest.arguments ?? {}) as Json;
  // bench_matrix records its arguments as strings.
  const cap = Number(args.short_max_output);
  out.output_cap = args.short_max_output !== undefined && Number.isFinite(cap) ? cap : null;
  return out;
}

/** Every way one run.yaml breaks the schema, as index.py's validate() reports them. */
const compiled = new WeakMap<Json, ValidateFunction>();

export function validate(run: string, data: Json, schema: Json): string[] {
  let check = compiled.get(schema);
  if (!check) {
    check = new Ajv2020({ allErrors: true, strict: false }).compile(schema);
    compiled.set(schema, check);
  }
  const problems = check(data)
    ? []
    : (check.errors ?? []).map((e) => `${run}: ${e.instancePath || "/"} ${e.message ?? ""}`);
  if (!run.startsWith(String(data.date ?? "").replaceAll("-", ""))) {
    problems.push(`${run}: date ${String(data.date)} does not match the folder name`);
  }
  return problems;
}

/** One run folder's run.yaml and data, or the problems that keep it out. */
export function loadRun(folder: string, run: string, schema: Json): { run: Run } | { problems: string[] } {
  const data = parse(readFileSync(join(folder, "run.yaml"), "utf8")) as Json;
  const problems = validate(run, data, schema);
  if (problems.length) return { problems };
  const series = ((data.series ?? []) as Json[]).map((s) => ({ ...s, ...points(folder, s) }) as Series);
  const info = serverInfo(folder);
  return { run: { run, ...data, series, ...(info ? { serverInfo: info } : {}) } as Run };
}

const SERVER_KEYS = [
  "tp_size",
  "ep_size",
  "dp_size",
  "pp_size",
  "quantization",
  "kv_cache_dtype",
  "speculative_algorithm",
  "speculative_adaptive",
  "speculative_num_steps",
];
// Weight formats a checkpoint folder name can carry (the RAM copies are named after their
// serving profile, e.g. ...-w8a8-int8-v3-...). Only the format is kept, never the path.
const WEIGHT_FORMATS: [RegExp, string][] = [
  [/w8a8[-_]int8/i, "W8A8 INT8"],
  [/w8a8/i, "W8A8"],
  [/w4a8/i, "W4A8"],
  [/fp8/i, "FP8"],
  [/bf16/i, "BF16"],
];

/** The parallelism and precision settings of a saved SGLang server-info.json, if any. */
function serverInfo(folder: string): Record<string, unknown> | undefined {
  const file = join(folder, "server-info.json");
  if (!existsSync(file)) return undefined;
  const info = JSON.parse(readFileSync(file, "utf8")) as Json;
  const picked: Record<string, unknown> = Object.fromEntries(
    SERVER_KEYS.filter((k) => info[k] !== undefined && info[k] !== null).map((k) => [k, info[k]]),
  );
  const weights = WEIGHT_FORMATS.find(([re]) => re.test(String(info.model_path ?? "")));
  if (weights) picked.weights_from_path = weights[1];
  return Object.keys(picked).length ? picked : undefined;
}

/** A generated README's "Measured with `tool` (file): `arguments`." line as a shell code
 * block (rendered with a copy button) instead of one long inline code span. */
export function commandBlocks(text: string): string {
  return text.replace(
    /^Measured with `([^`]+)`( \([^)]*\))?: `([^`]+)`\.?[ \t]*$/gm,
    (_, tool: string, source: string | undefined, args: string) =>
      `Measured with \`${tool}\`${source ?? ""}:\n\n\`\`\`sh\n${tool} ${args}\n\`\`\``,
  );
}

/** A generated README's "Server settings (from `server-info.json`): `key` value, ..." line
 * as a key/value list instead of one long paragraph. */
export function settingsList(text: string): string {
  return text.replace(
    /^Server settings \(from `server-info\.json`\): (.+?)\.?[ \t]*$/gm,
    (line: string, body: string) => {
      // Settings the run page's metadata grid already shows are left out here.
      const items = [...body.matchAll(/`([^`]+)` ([^,]+)(?:, |$)/g)]
        .filter(([, k]) => !SERVER_KEYS.includes(k))
        .map(([, k, v]) => `- \`${k}\`: ${v.trim()}`);
      return items.length ? `Server settings (from \`server-info.json\`):\n\n${items.join("\n")}` : line;
    },
  );
}

/** Links whose text is a run folder name read as that run's title instead. */
export function runLinkTitles(text: string, titles: Map<string, string>): string {
  return text.replace(
    /\[(\d{8}-[^\]\s]+)\]\(([^)]*\/results\/([^/)]+)\/[^)]*)\)/g,
    (all: string, label: string, href: string, id: string) =>
      label === id && titles.has(id) ? `[${titles.get(id)}](${href})` : all,
  );
}

/** The README text without its first H1, which the page title repeats. */
export function readmeBody(folder: string): string | null {
  const file = join(folder, "README.md");
  if (!existsSync(file)) return null;
  // The H1 (the page title) and a generated "date, cards x GPU, engine." line (the metadata
  // grid) are left out.
  const body = readFileSync(file, "utf8")
    .replace(/^\s*#\s[^\n]*\n+/, "")
    .replace(/^\d{4}-\d{2}-\d{2}, \d+ x [^\n]+\.\n+/, "");
  return settingsList(commandBlocks(body));
}

/** The series whose short-prompt sweep is longest: the run's main numbers. */
export function mainSeries(run: Run): Series | undefined {
  return [...run.series].sort((a, b) => b.short.length - a.short.length)[0];
}

export const at = (pts: Point[], level: number): Point | undefined => pts.find((p) => p.concurrency === level);

export const speculation = (run: Run): string | undefined => run.speculative?.method;

/** A labelled line per arm: the run's own series, or for a comparison its constituents'
 * main series, named by their speculative method when recorded. */
export function arms(run: Run, byId: Map<string, Run>): { label: string; run: Run; points: Point[] }[] {
  const parts = (run.constituents ?? []).map((id) => byId.get(id)).filter((r): r is Run => !!r);
  if (parts.length) {
    return parts
      .map((r) => ({ label: speculation(r) ?? r.title, run: r, points: mainSeries(r)?.short ?? [] }))
      .filter((a) => a.points.length)
      .sort((a, b) => order(a.label) - order(b.label));
  }
  return run.series.filter((s) => s.short.length).map((s) => ({ label: s.label, run, points: s.short }));
}

// Baseline first, then the speculative methods in the order the palette assigns them.
const METHODS = ["none", "MTP", "DFlash2", "DSpark"];
const order = (label: string): number => {
  const i = METHODS.indexOf(label);
  return i < 0 ? METHODS.length : i;
};

/** The comparisons that list RUN among their constituents. */
export const comparisonsOf = (run: Run, all: Run[]): Run[] => all.filter((r) => r.constituents?.includes(run.run));
