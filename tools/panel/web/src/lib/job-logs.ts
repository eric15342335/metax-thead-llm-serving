import { useSyncExternalStore } from "react";

export interface JobLog {
  lines: string[];
  /** Lines trimmed from the front, so a reader can tell how many it has already drawn. */
  dropped: number;
  /** Changes whenever the log is emptied. */
  epoch: number;
}

const MAX_LINES = 4000;
const FLUSH_MS = 50;
const EMPTY: JobLog = { lines: [], dropped: 0, epoch: 0 };

const logs = new Map<string, JobLog>();
const pending = new Map<string, string[]>();
const listeners = new Set<() => void>();
let timer: ReturnType<typeof setTimeout> | undefined;

function notify() {
  for (const listener of listeners) listener();
}

function flush() {
  timer = undefined;
  for (const [id, added] of pending) {
    const old = logs.get(id) ?? EMPTY;
    const all = [...old.lines, ...added];
    const extra = Math.max(0, all.length - MAX_LINES);
    logs.set(id, { ...old, lines: all.slice(extra), dropped: old.dropped + extra });
  }
  pending.clear();
  notify();
}

/** Lines arrive in bursts, so they are collected and published together. */
export function appendJobLine(id: string, line: string) {
  const lines = pending.get(id);
  if (lines) lines.push(line);
  else pending.set(id, [line]);
  if (timer === undefined) timer = setTimeout(flush, FLUSH_MS);
}

export function clearJobLog(id: string) {
  pending.delete(id);
  logs.set(id, { lines: [], dropped: 0, epoch: (logs.get(id)?.epoch ?? 0) + 1 });
  notify();
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

export function useJobLog(id: string | null | undefined) {
  return useSyncExternalStore(subscribe, () => (id ? logs.get(id) : undefined) ?? EMPTY);
}
