// Display names and the one rounding rule per metric (design: throughput 1 decimal with a
// thousands comma, TTFT and TPOT whole ms or 1 decimal below 10 ms, latency 2 decimals in s).
import type { Run } from "./runs.ts";

const GPUS: Record<string, string> = { c550: "MetaX C550", "ppu-zw810": "T-Head PPU-ZW810" };
const MODELS: Record<string, string> = {
  "glm-5.3-flash": "GLM-5.3-Flash",
  "deepseek-v4-flash": "DeepSeek V4 Flash",
  "qwen3.8-flash-next": "Qwen3.8 Flash Next",
  "qwen3.8-27b": "Qwen3.8 27B",
  "minimax-h3": "MiniMax H3",
  diffusiongemma: "DiffusionGemma",
  "embeddinggemma-2": "EmbeddingGemma 2",
  none: "No model",
};
const ENGINES: Record<string, string> = { sglang: "SGLang", vllm: "vLLM" };

export const gpuName = (name: string): string => GPUS[name] ?? name;
export const modelName = (model: string): string => MODELS[model] ?? model;
export const engineName = (name: string): string => ENGINES[name] ?? name;

export const hardware = (run: Run): string =>
  run.gpu.cards === "unknown" ? gpuName(run.gpu.name) : `${run.gpu.cards}× ${gpuName(run.gpu.name)}`;

export const stack = (run: Run): string =>
  run.engine.name === "unknown" || run.engine.name === "none"
    ? "Not recorded"
    : `${engineName(run.engine.name)} ${run.engine.version === "unknown" ? "" : run.engine.version}`.trim();

export const methodName = (method: string | undefined): string =>
  method === undefined ? "Not recorded" : method === "none" ? "None" : method;

export const label = (text: string): string => text.replaceAll("-", " ").replace(/^./, (c) => c.toUpperCase());

const NUMBER = new Intl.NumberFormat("en-US", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
const TWO = new Intl.NumberFormat("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const WHOLE = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });

const DASH = "—";

export function tokens(value: number | null | undefined): string {
  return value === null || value === undefined ? DASH : NUMBER.format(value);
}

export function ms(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined) return DASH;
  const value = seconds * 1000;
  return value < 10 ? NUMBER.format(value) : WHOLE.format(value);
}

export function sec(seconds: number | null | undefined): string {
  return seconds === null || seconds === undefined ? DASH : TWO.format(seconds);
}

export const count = (value: number): string => WHOLE.format(value);

/** "+43.6%" style change of VALUE against BASE, or "" when either is missing. */
export function delta(value: number | null | undefined, base: number | null | undefined): string {
  if (!value || !base) return "";
  const change = ((value - base) / base) * 100;
  return `${change >= 0 ? "+" : "−"}${NUMBER.format(Math.abs(change))}%`;
}
