import { stripAnsi } from "./format";

export type Category = "prefill" | "decode" | "transfer" | "reqstats" | "http" | "problem";

export const CATEGORIES: { id: Category; label: string; tag: string }[] = [
  { id: "prefill", label: "Prefill", tag: "PRE" },
  { id: "decode", label: "Decode", tag: "DEC" },
  { id: "transfer", label: "Mooncake / Transfer", tag: "XFR" },
  { id: "reqstats", label: "ReqTimeStats", tag: "REQ" },
  { id: "http", label: "HTTP", tag: "HTTP" },
  { id: "problem", label: "Errors / Warn", tag: "ERR" },
];

const PATTERNS: [Category, RegExp][] = [
  ["prefill", /Prefill batch/],
  ["decode", /Decode batch/],
  ["transfer", /transfer_engine_impl|MLA-DEDUP-TIMING|KVTransferError|[Mm]ooncake/],
  ["reqstats", /ReqTimeStats/],
  ["http", /\b(?:GET|POST|PUT|DELETE) \/v1\//],
];

const ERROR =
  /\b(?:ERROR|CRITICAL|FATAL)\b|Traceback|\bOOM\b|out of memory|OutOfMemoryError|KVTransferError/;
const WARN = /\bWARN(?:ING)?\b/;
/** Health probes and load polls repeat every few seconds and bury everything else. */
const NOISE = /HEALTH_CHECK|GET \/v1\/loads/;

export type Severity = "error" | "warn" | "info";

export interface LogLine {
  /** 1-based position in the fetched tail. */
  number: number;
  text: string;
  categories: Set<Category>;
  severity: Severity;
  noise: boolean;
}

/** Classifies each line; indented lines after an error (a traceback body) inherit its severity. */
export function parseLog(raw: string[]): LogLine[] {
  let previous: LogLine | undefined;
  return raw.map((line, index) => {
    const text = stripAnsi(line);
    const categories = new Set<Category>();
    for (const [category, pattern] of PATTERNS) if (pattern.test(text)) categories.add(category);
    let severity: Severity = ERROR.test(text) ? "error" : WARN.test(text) ? "warn" : "info";
    if (severity === "info" && previous?.severity === "error" && /^\s/.test(text))
      severity = "error";
    if (severity !== "info") categories.add("problem");
    previous = { number: index + 1, text, categories, severity, noise: NOISE.test(text) };
    return previous;
  });
}

/** The tag shown in the gutter: severity first, then the most specific category. */
export function lineTag(line: LogLine) {
  if (line.severity === "error") return "ERR";
  if (line.severity === "warn") return "WRN";
  if (line.noise) return "NOISE";
  return CATEGORIES.find(({ id }) => line.categories.has(id))?.tag ?? "";
}

export interface LogFilter {
  /** Empty means every category. */
  categories: Set<Category>;
  hideNoise: boolean;
  search: string;
}

export function filterLog(lines: LogLine[], { categories, hideNoise, search }: LogFilter) {
  const needle = search.toLowerCase();
  return lines.filter(
    (line) =>
      !(hideNoise && line.noise) &&
      (categories.size === 0 || [...categories].some((id) => line.categories.has(id))) &&
      (!needle || line.text.toLowerCase().includes(needle)),
  );
}

export function countMatches(lines: LogLine[], search: string) {
  if (!search) return 0;
  const needle = search.toLowerCase();
  let total = 0;
  for (const line of lines) {
    const hay = line.text.toLowerCase();
    for (let at = hay.indexOf(needle); at !== -1; at = hay.indexOf(needle, at + needle.length))
      total++;
  }
  return total;
}

/** The JSON object inside a line, pretty-printed, or null when there is none. */
export function lineJson(text: string) {
  const start = text.indexOf("{");
  const end = text.lastIndexOf("}");
  if (start === -1 || end <= start) return null;
  try {
    return JSON.stringify(JSON.parse(text.slice(start, end + 1)), null, 2);
  } catch {
    return null;
  }
}
