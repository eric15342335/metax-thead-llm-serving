import type { NodeStatus } from "../lib/api";
import { cn } from "../lib/cn";

export type Level = "ok" | "warn" | "err" | "unknown" | "info";

const DOTS = {
  ok: "bg-ok",
  warn: "bg-warn",
  err: "bg-err",
  unknown: "bg-muted",
  info: "bg-info",
};
const TEXTS = {
  ok: "text-ok",
  warn: "text-warn",
  err: "text-err",
  unknown: "text-muted",
  info: "text-info",
};
const PILLS = {
  ok: "border-ok/30 bg-ok-soft text-ok",
  warn: "border-warn/30 bg-warn-soft text-warn",
  err: "border-err/30 bg-err-soft text-err",
  unknown: "border-hairline-strong bg-subtle text-muted",
  info: "border-info/30 bg-info-soft text-info",
};

export function Dot({ level }: { level: Level }) {
  return <span aria-hidden="true" className={cn("size-2 shrink-0 rounded-full", DOTS[level])} />;
}

export function Badge({ level, children }: { level: Level; children: string }) {
  return (
    <span className={cn("inline-flex items-center gap-1.5 whitespace-nowrap text-xs font-medium", TEXTS[level])}>
      <Dot level={level} />
      {children}
    </span>
  );
}

export function Pill({
  level,
  children,
  className,
}: {
  level: Level;
  children: string;
  className?: string;
}) {
  return (
    <span
      className={cn(
        "inline-flex items-center justify-center whitespace-nowrap rounded-full border px-2 py-0.5 font-mono text-[11px] font-medium leading-none",
        PILLS[level],
        className,
      )}
    >
      {children}
    </span>
  );
}

export function nodeLevel(status: NodeStatus | undefined): [level: Level, text: string] {
  if (!status) return ["unknown", "not checked"];
  if (!status.reachable) return ["err", "unreachable"];
  return status.sglang?.up ? ["ok", "up"] : ["warn", "SGLang down"];
}

export function sglangLevel(status: NodeStatus | undefined): [level: Level, text: string] {
  if (!status) return ["unknown", "unknown"];
  if (!status.reachable) return ["err", "unreachable"];
  return status.sglang?.up ? ["ok", "up"] : ["err", "down"];
}

export function embedLevel(status: NodeStatus | undefined): [level: Level, text: string] {
  if (!status?.reachable) return ["unknown", "unknown"];
  return status.embed?.up ? ["ok", "up"] : ["warn", "down"];
}

export function watchLevel(status: NodeStatus | undefined): [level: Level, text: string] {
  if (!status?.reachable || !status.watch) return ["unknown", "unknown"];
  if (status.watch.running) return ["ok", "on"];
  return [status.watch.stopped ? "warn" : "err", status.watch.stopped ? "stopped" : "off"];
}

/** "running/queued", or "-" when the server does not report it. */
export function requestText(status: NodeStatus | undefined) {
  const running = status?.reachable ? (status.sglang?.running_reqs ?? null) : null;
  return running === null ? "-" : `${running}/${status?.sglang?.queue_reqs ?? 0}`;
}

export function Notice({ children }: { children: string }) {
  return (
    <p
      role="alert"
      className="rounded-md border border-err/40 bg-err-soft px-3 py-2 text-err"
    >
      {children}
    </p>
  );
}

/** A crisp usage bar; the number beside it carries the value, so it is hidden from readers. */
export function Meter({ percent }: { percent: number }) {
  const clamped = Math.min(100, Math.max(0, percent));
  const fill = clamped >= 95 ? "bg-err" : clamped >= 85 ? "bg-warn" : "bg-accent";
  return (
    <span aria-hidden="true" className="block h-1.5 w-full overflow-hidden rounded-full bg-hairline">
      <span className={cn("block h-full rounded-full transition-all", fill)} style={{ width: `${clamped}%` }} />
    </span>
  );
}
