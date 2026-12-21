import { cva } from "class-variance-authority";
import type { NodeStatus } from "../lib/api";
import { cn } from "../lib/cn";

export type Level = "ok" | "warn" | "err" | "unknown" | "info";

const MARKS = {
  ok: "text-ok-mark",
  warn: "text-warn-mark",
  err: "text-err-mark",
  unknown: "text-muted",
  info: "text-info-mark",
};
const TEXTS = {
  ok: "text-ok",
  warn: "text-warn",
  err: "text-err",
  unknown: "text-muted",
  info: "text-info",
};
const pillVariants = cva(
  "inline-flex h-6 items-center justify-center gap-1.5 whitespace-nowrap border px-2 font-medium font-mono text-xs leading-none",
  {
    variants: {
      level: {
        ok: "border-ok-line bg-ok-soft text-ok",
        warn: "border-warn-line bg-warn-soft text-warn",
        err: "border-err-line bg-err-soft text-err",
        unknown: "border-hairline-strong bg-subtle text-ink",
        info: "border-info-line bg-info-soft text-info",
      },
    },
  },
);

/** Each level has its own shape, so status never depends on colour alone. */
const SHAPES = {
  ok: <rect x="1" y="1" width="8" height="8" fill="currentColor" />,
  warn: <path d="M5 0.5 9.5 9.5H0.5Z" fill="currentColor" />,
  err: (
    <path
      d="M1 1 9 9M9 1 1 9"
      stroke="currentColor"
      strokeWidth="2.2"
      strokeLinecap="square"
      fill="none"
    />
  ),
  unknown: (
    <rect
      x="1.5"
      y="1.5"
      width="7"
      height="7"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.5"
    />
  ),
  info: <path d="M5 0.5 9.5 5 5 9.5 0.5 5Z" fill="currentColor" />,
};

export function Dot({ level, className }: { level: Level; className?: string }) {
  return (
    <svg
      aria-hidden="true"
      viewBox="0 0 10 10"
      className={cn("size-2.5 shrink-0", MARKS[level], className)}
    >
      {SHAPES[level]}
    </svg>
  );
}

export function Badge({ level, children }: { level: Level; children: string }) {
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1.5 whitespace-nowrap font-medium text-xs",
        TEXTS[level],
      )}
    >
      <Dot level={level} />
      {children}
    </span>
  );
}

/** A square tag; its text carries the meaning and the tint only reinforces it. */
export function Pill({
  level,
  children,
  className,
}: {
  level: Level;
  children: string;
  className?: string;
}) {
  return <span className={cn(pillVariants({ level }), className)}>{children}</span>;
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
      className="flex items-start gap-2 border border-err-line border-l-4 border-l-err-mark bg-err-soft px-3 py-2 text-err"
    >
      <Dot level="err" className="mt-1" />
      {children}
    </p>
  );
}

/** A crisp usage bar; the number beside it carries the value, so it is hidden from readers. */
export function Meter({ percent }: { percent: number }) {
  const clamped = Math.min(100, Math.max(0, percent));
  const fill = clamped >= 95 ? "bg-err-mark" : clamped >= 85 ? "bg-warn-mark" : "bg-accent";
  return (
    <span aria-hidden="true" className="block h-1.5 w-full overflow-hidden bg-subtle">
      <span
        className={cn("block h-full transition-[width] duration-300", fill)}
        style={{ width: `${clamped}%` }}
      />
    </span>
  );
}
