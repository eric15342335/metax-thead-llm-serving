import { AnimatePresence } from "motion/react";
import * as m from "motion/react-m";
import { ToggleGroup } from "radix-ui";
import { type KeyboardEvent, lazy, type PointerEvent, Suspense, useEffect, useState } from "react";
import type { Job } from "../lib/api";
import { copyText } from "../lib/clipboard";
import { cn } from "../lib/cn";
import { fmtElapsed, stripAnsi } from "../lib/format";
import { clearJobLog, useJobLog } from "../lib/job-logs";
import { type JobTimes, jobTarget, useJobs } from "../lib/jobs";
import { Button, buttonVariants } from "./button";
import { Motion } from "./motion";
import { ScrollArea } from "./scroll-area";
import { Badge, Dot, type Level } from "./status";

const TerminalView = lazy(() => import("./terminal-view"));
const MIN_HEIGHT = 160;
const SHOWN_JOBS = 12;

function jobLevel(job: Job): [level: Level, text: string] {
  if (job.status === "running") return ["warn", "Running"];
  if (job.status === "done") return ["ok", "Exit 0"];
  if (job.status === "stopped") return ["warn", `Stopped (${job.exit_code ?? "-"})`];
  return ["err", `Exit ${job.exit_code ?? "?"}`];
}

function clampHeight(height: number) {
  return Math.max(MIN_HEIGHT, Math.min(window.innerHeight * 0.65, height));
}

export default function JobsDrawer({ dark }: { dark: boolean }) {
  const { open } = useJobs();
  return (
    <Motion>
      <AnimatePresence>{open && <Drawer dark={dark} />}</AnimatePresence>
    </Motion>
  );
}

function Drawer({ dark }: { dark: boolean }) {
  const { jobs, activeId, times, select, stop, setOpen } = useJobs();
  const [height, setHeight] = useState(() => clampHeight(300));
  const job = jobs.find((item) => item.job_id === activeId);
  const log = useJobLog(activeId);

  function drag(event: PointerEvent<HTMLButtonElement>) {
    if (event.currentTarget.hasPointerCapture(event.pointerId))
      setHeight(clampHeight(window.innerHeight - event.clientY));
  }

  function nudge(event: KeyboardEvent) {
    const step = { ArrowUp: 24, ArrowDown: -24 }[event.key];
    if (!step) return;
    event.preventDefault();
    setHeight((old) => clampHeight(old + step));
  }

  return (
    <m.section
      aria-label="Live output"
      initial={{ y: "100%" }}
      animate={{ y: 0 }}
      exit={{ y: "100%" }}
      transition={{ duration: 0.18 }}
      style={{ height }}
      className="glass-strong relative z-10 flex shrink-0 flex-col border-x-0 border-b-0"
    >
      <button
        type="button"
        aria-label="Resize live output with the up and down arrow keys"
        className="group flex h-2 w-full shrink-0 cursor-row-resize touch-none items-center justify-center"
        onPointerDown={(event) => event.currentTarget.setPointerCapture(event.pointerId)}
        onPointerMove={drag}
        onKeyDown={nudge}
      >
        <span className="h-0.5 w-10 bg-hairline-strong group-hover:bg-muted" />
      </button>
      <div className="flex flex-wrap items-center gap-2 border-hairline border-b px-3 pb-2">
        <ScrollArea className="min-w-0 flex-1">
          <ToggleGroup.Root
            type="single"
            aria-label="Jobs"
            value={activeId ?? ""}
            onValueChange={(id) => id && select(id)}
            className="flex w-max gap-1 p-0.5 pb-2"
          >
            {jobs.slice(0, SHOWN_JOBS).map((item) => {
              const [level, text] = jobLevel(item);
              return (
                <ToggleGroup.Item
                  key={item.job_id}
                  value={item.job_id}
                  className={cn(
                    buttonVariants({ tone: "ghost" }),
                    "data-[state=on]:border-accent-line data-[state=on]:bg-accent-soft data-[state=on]:font-semibold",
                  )}
                >
                  <Dot level={level} />
                  <span className="sr-only">{text}</span>
                  {item.action}
                  <span className="max-w-32 truncate font-mono text-muted text-xs">
                    {jobTarget(item)}
                  </span>
                </ToggleGroup.Item>
              );
            })}
          </ToggleGroup.Root>
        </ScrollArea>
        {job && <Badge level={jobLevel(job)[0]}>{jobLevel(job)[1]}</Badge>}
        {job && <Elapsed times={times[job.job_id]} />}
        {job?.status === "running" && (
          <Button tone="danger" onClick={() => void stop(job.job_id)}>
            Stop job
          </Button>
        )}
        <Button disabled={!log.lines.length} onClick={() => activeId && clearJobLog(activeId)}>
          Clear
        </Button>
        <Button
          disabled={!log.lines.length}
          onClick={() => void copyText(stripAnsi(log.lines.join("\n")), "job output")}
        >
          Copy
        </Button>
        <Button onClick={() => setOpen(false)}>Close</Button>
      </div>
      <p className="max-h-16 overflow-y-auto break-all border-hairline border-b px-3 py-1.5 font-mono text-muted text-xs">
        {job ? job.display_command : "No jobs yet. Run an action to see its output here."}
      </p>
      {job && (
        <Suspense
          fallback={
            <pre className="min-h-0 flex-1 overflow-auto px-3 py-2 font-mono text-xs">
              {stripAnsi(log.lines.join("\n"))}
            </pre>
          }
        >
          <TerminalView key={job.job_id} log={log} dark={dark} />
        </Suspense>
      )}
    </m.section>
  );
}

function Elapsed({ times }: { times: JobTimes | undefined }) {
  const [now, setNow] = useState(Date.now);
  const running = times && !times.ended;
  useEffect(() => {
    if (!running) return;
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, [running]);
  if (!times) return null;
  return (
    <span className="text-muted tabular-nums">
      <span className="sr-only">Elapsed </span>
      {fmtElapsed((times.ended ?? now) - times.started)}
    </span>
  );
}
