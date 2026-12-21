import { useQuery } from "@tanstack/react-query";
import { useVirtualizer } from "@tanstack/react-virtual";
import {
  ArrowDownToLine,
  ClipboardCopy,
  EyeOff,
  RefreshCw,
  Search,
  WrapText,
  X,
} from "lucide-react";
import { Separator, ToggleGroup } from "radix-ui";
import { type ReactNode, useDeferredValue, useEffect, useMemo, useRef, useState } from "react";
import { api, type LogTail } from "../lib/api";
import { copyText } from "../lib/clipboard";
import { cn } from "../lib/cn";
import { fmtNum } from "../lib/format";
import {
  CATEGORIES,
  type Category,
  countMatches,
  filterLog,
  type LogLine,
  lineJson,
  lineTag,
  parseLog,
} from "../lib/log-lines";
import { ActionButton } from "./action-button";
import { Button } from "./button";
import { Field, Input, Select, Switch } from "./fields";
import { Notice } from "./status";

// The panel server clamps a tail to 1000 lines, so a larger choice would be a lie.
const LINE_OPTIONS = [150, 500, 1000].map((lines) => ({ value: String(lines), label: lines }));
const FOLLOW_MS = 5000;
const ROW_PX = 24;

const GUTTER: Record<string, string> = {
  ERR: "bg-err-mark",
  WRN: "bg-warn-mark",
  PRE: "bg-accent",
  DEC: "bg-(--cyan-9)",
  XFR: "bg-(--cyan-a8)",
  REQ: "bg-(--slate-a9)",
  HTTP: "bg-(--slate-a7)",
};

const ALL = "all";
const DIVIDER = "h-6 w-px bg-hairline-strong";
const CHIP =
  "group inline-flex h-8 items-center gap-2 border border-hairline-strong bg-field px-2.5 font-medium text-ink transition-colors hover:border-accent-line hover:bg-accent-soft data-[state=on]:border-accent data-[state=on]:bg-accent data-[state=on]:text-on-accent";

const ROW_TINT: Record<string, string> = {
  ERR: "bg-err-soft",
  WRN: "bg-warn-soft",
};

function Highlight({ text, needle }: { text: string; needle: string }) {
  if (!needle) return text;
  const lower = text.toLowerCase();
  const parts: ReactNode[] = [];
  let from = 0;
  for (let at = lower.indexOf(needle); at !== -1; at = lower.indexOf(needle, from)) {
    parts.push(text.slice(from, at), <mark key={at}>{text.slice(at, at + needle.length)}</mark>);
    from = at + needle.length;
  }
  parts.push(text.slice(from));
  return parts;
}

export function LogsTab({ port, profile }: { port: number; profile: string }) {
  const [count, setCount] = useState(500);
  const [search, setSearch] = useState("");
  const [categories, setCategories] = useState<Set<Category>>(new Set());
  const [hideNoise, setHideNoise] = useState(true);
  const [wrap, setWrap] = useState(true);
  const [follow, setFollow] = useState(false);
  const [open, setOpen] = useState<LogLine | null>(null);
  const tail = useQuery({
    queryKey: ["log-tail", port, count],
    queryFn: () => api<LogTail>(`/api/log-tail?port=${port}&lines=${count}`),
    refetchInterval: follow ? FOLLOW_MS : false,
  });
  const { data } = tail;
  const deferredSearch = useDeferredValue(search);
  const needle = deferredSearch.toLowerCase();

  const lines = useMemo(() => parseLog(data?.lines ?? []), [data]);
  const shown = useMemo(
    () => filterLog(lines, { categories, hideNoise, search: deferredSearch }),
    [lines, categories, hideNoise, deferredSearch],
  );
  const counts = useMemo(() => {
    const visible = hideNoise ? lines.filter((line) => !line.noise) : lines;
    return Object.fromEntries(
      CATEGORIES.map(({ id }) => [id, visible.filter((line) => line.categories.has(id)).length]),
    ) as Record<Category, number>;
  }, [lines, hideNoise]);
  const noise = useMemo(() => lines.filter((line) => line.noise).length, [lines]);
  const matches = useMemo(() => countMatches(shown, deferredSearch), [shown, deferredSearch]);
  const problem = tail.error?.message ?? data?.error;

  const scroller = useRef<HTMLDivElement>(null);
  const virtual = useVirtualizer({
    count: shown.length,
    getScrollElement: () => scroller.current,
    estimateSize: () => ROW_PX,
    overscan: 24,
    initialRect: { width: 960, height: 480 },
  });

  // Logs grow at the bottom, so open at the newest line, and stay there while following.
  const last = shown.length - 1;
  const firstData = useRef(true);
  useEffect(() => {
    if (last < 0 || !(follow || firstData.current)) return;
    firstData.current = false;
    virtual.scrollToIndex(last, { align: "end" });
  }, [last, follow, virtual]);

  // Row heights depend on wrapping, so drop the measured ones when it changes.
  useEffect(() => {
    if (wrap !== undefined) virtual.measure();
  }, [wrap, virtual]);

  const summary = deferredSearch
    ? `${fmtNum(shown.length)} of ${fmtNum(lines.length)} lines, ${fmtNum(matches)} matches`
    : `${fmtNum(shown.length)} of ${fmtNum(lines.length)} lines`;

  return (
    <div className="flex min-h-[34rem] flex-1 flex-col gap-3">
      <div className="flex flex-wrap items-center gap-2">
        <div className="mr-auto grid min-w-0 gap-0.5">
          <h2 className="font-semibold text-base">Server log tail</h2>
          {data?.log && (
            <p className="font-mono text-muted text-xs [overflow-wrap:anywhere]">
              {data.log} ({fmtNum(data.size_bytes)} bytes, modified {data.mtime_utc})
            </p>
          )}
        </div>
        <ActionButton action="pull_logs_dry" port={port} profile={profile} />
        <ActionButton action="pull_logs_apply" port={port} profile={profile} />
      </div>
      {problem && <Notice>{`The log could not be read: ${problem}`}</Notice>}
      <section aria-label="Log viewer" className="glass flex min-h-0 flex-1 flex-col">
        <div className="grid gap-2 border-hairline-strong border-b bg-glass-strong p-2.5">
          <div className="flex flex-wrap items-center gap-2">
            <div className="relative min-w-56 flex-1">
              <Search
                aria-hidden="true"
                className="pointer-events-none absolute top-2.5 left-2.5 size-4 text-muted"
              />
              <Input
                type="search"
                aria-label="Search lines"
                placeholder="Search lines"
                className="w-full pl-8"
                value={search}
                onChange={(event) => setSearch(event.target.value)}
              />
            </div>
            <p aria-live="polite" className="font-mono text-muted text-xs">
              {summary}
            </p>
            <Field id="line-count" label="Lines" className="flex items-center gap-2">
              <Select
                id="line-count"
                className="w-24 font-mono"
                value={String(count)}
                onValueChange={(next) => setCount(Number(next))}
                options={LINE_OPTIONS}
              />
            </Field>
            <Button disabled={tail.isFetching} onClick={() => void tail.refetch()}>
              <RefreshCw
                aria-hidden="true"
                className={tail.isFetching ? "size-4 animate-spin" : "size-4"}
              />
              Refresh tail
            </Button>
            <Button
              disabled={!shown.length}
              onClick={() =>
                void copyText(
                  shown.map((line) => line.text).join("\n"),
                  `${fmtNum(shown.length)} log lines`,
                )
              }
            >
              <ClipboardCopy aria-hidden="true" className="size-4" />
              Copy filtered
            </Button>
          </div>
          <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
            <ToggleGroup.Root
              type="multiple"
              aria-label="Categories"
              // "All" is pressed exactly when no category is, and pressing it clears the others.
              value={categories.size ? [...categories] : [ALL]}
              onValueChange={(next) => {
                const picked = next.filter((id): id is Category => id !== ALL);
                setCategories(new Set(next.includes(ALL) && categories.size ? [] : picked));
              }}
              className="flex flex-wrap items-center gap-1.5"
            >
              <ToggleGroup.Item value={ALL} className={CHIP}>
                All
              </ToggleGroup.Item>
              {CATEGORIES.map(({ id, label }) => (
                <ToggleGroup.Item key={id} value={id} className={CHIP}>
                  {label}
                  <span
                    className={cn(
                      "font-mono text-xs group-data-[state=on]:text-on-accent",
                      id === "problem" && counts[id] > 0 ? "text-err" : "text-muted",
                    )}
                  >
                    {fmtNum(counts[id])}
                  </span>
                </ToggleGroup.Item>
              ))}
            </ToggleGroup.Root>
            {/* The view switches stay together, right-aligned, wherever the chips wrap. */}
            <div className="ml-auto flex items-center gap-3">
              <Switch
                id="log-hide-noise"
                checked={hideNoise}
                onCheckedChange={setHideNoise}
                label={
                  <>
                    <EyeOff aria-hidden="true" className="size-4 text-muted" />
                    {`Hide noise (${fmtNum(noise)})`}
                  </>
                }
              />
              <Separator.Root decorative orientation="vertical" className={DIVIDER} />
              <Switch
                id="log-wrap"
                checked={wrap}
                onCheckedChange={setWrap}
                label={
                  <>
                    <WrapText aria-hidden="true" className="size-4 text-muted" />
                    Wrap
                  </>
                }
              />
              <Switch
                id="log-follow"
                checked={follow}
                onCheckedChange={setFollow}
                label={
                  <>
                    <ArrowDownToLine aria-hidden="true" className="size-4 text-muted" />
                    Follow tail
                  </>
                }
              />
            </div>
          </div>
        </div>
        <div
          ref={scroller}
          role="log"
          aria-label="Server log tail"
          // role=log is polite by default; re-reading hundreds of lines on every poll is noise.
          aria-live="off"
          className="relative min-h-0 flex-1 overflow-auto bg-field font-mono text-xs leading-6"
        >
          {tail.isPending && <p className="p-4 text-muted">Reading the newest sglang log</p>}
          {data && !shown.length && (
            <p className="p-4 text-muted">
              {lines.length ? "No lines match the filters." : "The log is empty."}
            </p>
          )}
          <div
            className={cn("relative", !wrap && "min-w-max")}
            style={{ height: virtual.getTotalSize() }}
          >
            {virtual.getVirtualItems().map((item) => {
              const line = shown[item.index];
              if (!line) return null;
              const tag = lineTag(line);
              return (
                <button
                  type="button"
                  key={line.number}
                  data-index={item.index}
                  ref={virtual.measureElement}
                  onClick={() => setOpen(line)}
                  className={cn(
                    "absolute top-0 left-0 grid w-full grid-cols-[3px_3.5rem_3.25rem_1fr] text-left hover:bg-accent-soft focus-visible:outline-offset-[-2px]",
                    ROW_TINT[tag],
                    open?.number === line.number && "bg-accent-soft",
                    !wrap && "w-max min-w-full",
                  )}
                  style={{ transform: `translateY(${item.start}px)` }}
                >
                  <span aria-hidden="true" className={GUTTER[tag] ?? ""} />
                  <span className="select-none pr-3 text-right text-muted">
                    <span className="sr-only">Line </span>
                    {line.number}
                  </span>
                  <span className="select-none font-semibold text-muted">
                    {tag}
                    <span className="sr-only">: </span>
                  </span>
                  <span
                    className={cn(
                      "pr-3",
                      wrap ? "whitespace-pre-wrap [overflow-wrap:anywhere]" : "whitespace-pre",
                    )}
                  >
                    <Highlight text={line.text} needle={needle} />
                  </span>
                </button>
              );
            })}
          </div>
        </div>
        {open && <LineDetail line={open} onClose={() => setOpen(null)} />}
      </section>
    </div>
  );
}

function LineDetail({ line, onClose }: { line: LogLine; onClose: () => void }) {
  const json = lineJson(line.text);
  return (
    <section
      aria-label={`Line ${line.number} detail`}
      className="grid max-h-[45%] min-h-0 grid-rows-[auto_1fr] border-hairline-strong border-t bg-glass-strong"
    >
      <div className="flex flex-wrap items-center gap-2 border-hairline border-b px-3 py-1.5">
        <h3 className="mr-auto font-semibold">
          Line {line.number}
          <span className="ml-2 font-mono font-normal text-muted text-xs">
            {CATEGORIES.filter(({ id }) => line.categories.has(id))
              .map(({ label }) => label)
              .join(", ") || "Uncategorised"}
          </span>
        </h3>
        <Button size="sm" onClick={() => void copyText(line.text, `line ${line.number}`)}>
          <ClipboardCopy aria-hidden="true" className="size-4" />
          Copy line
        </Button>
        <Button tone="ghost" size="icon-sm" aria-label="Close line detail" onClick={onClose}>
          <X aria-hidden="true" className="size-4" />
        </Button>
      </div>
      <div className="overflow-auto p-3 font-mono text-xs leading-5">
        <p className="whitespace-pre-wrap [overflow-wrap:anywhere]">{line.text}</p>
        {json && <pre className="mt-3 border border-hairline bg-field p-2 text-ink">{json}</pre>}
      </div>
    </section>
  );
}
