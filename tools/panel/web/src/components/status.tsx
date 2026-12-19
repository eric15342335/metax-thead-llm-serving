import type { NodeStatus } from "../lib/api";
import { cn } from "../lib/cn";

export type Level = "ok" | "warn" | "err" | "unknown";

const DOTS = { ok: "bg-ok", warn: "bg-warn", err: "bg-err", unknown: "bg-muted" };
const TEXTS = { ok: "text-ok", warn: "text-warn", err: "text-err", unknown: "text-muted" };

export function Dot({ level }: { level: Level }) {
  return <span aria-hidden="true" className={cn("size-2 shrink-0 rounded-full", DOTS[level])} />;
}

export function Badge({ level, children }: { level: Level; children: string }) {
  return (
    <span className={cn("inline-flex items-center gap-1.5 whitespace-nowrap", TEXTS[level])}>
      <Dot level={level} />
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
    <p role="alert" className="rounded-md border border-err bg-surface px-3 py-2 text-err">
      {children}
    </p>
  );
}

/** A thin usage bar; the number beside it carries the value, so it is hidden from readers. */
export function Meter({ percent }: { percent: number }) {
  return (
    <span aria-hidden="true" className="block h-1 w-full overflow-hidden rounded-full bg-hairline">
      <span
        className="block h-full bg-accent"
        style={{ width: `${Math.min(100, Math.max(0, percent))}%` }}
      />
    </span>
  );
}
