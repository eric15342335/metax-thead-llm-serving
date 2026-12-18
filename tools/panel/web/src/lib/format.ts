type Num = number | null | undefined;

export const NOT_EXPORTED = "not exported";

const ANSI = new RegExp(`${String.fromCharCode(27)}\\[[0-9;?]*[A-Za-z]`, "g");

/** Drops terminal colour and cursor codes, for output shown or copied as plain text. */
export function stripAnsi(text: string) {
  return text.replace(ANSI, "");
}

export function fmtNum(value: Num, decimals = 0, fallback = NOT_EXPORTED) {
  if (value === null || value === undefined || Number.isNaN(value)) return fallback;
  return value.toLocaleString("en-US", {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
}

export function fmtPct(ratio: Num) {
  return ratio === null || ratio === undefined || Number.isNaN(ratio)
    ? NOT_EXPORTED
    : `${(ratio * 100).toFixed(1)}%`;
}

export function fmtElapsed(ms: number) {
  const total = Math.max(0, Math.floor(ms / 1000));
  const pad = (n: number) => String(n).padStart(2, "0");
  const hours = Math.floor(total / 3600);
  const rest = `${pad(Math.floor(total / 60) % 60)}:${pad(total % 60)}`;
  return hours ? `${hours}:${rest}` : rest;
}
