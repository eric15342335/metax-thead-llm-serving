import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  createContext,
  type ReactNode,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { toast } from "sonner";
import { actionLabel } from "./actions";
import { type ActionPayload, api, errorText, type Job } from "./api";
import { refreshPorts } from "./fleet";
import { appendJobLine, clearJobLog } from "./job-logs";

const CHANGES_STATUS = new Set([
  "start",
  "stop",
  "restart",
  "abort_all",
  "embed_start",
  "embed_stop",
  "deploy",
]);
const POLL_MS = 3000;

export interface JobTimes {
  started: number;
  ended?: number;
}

interface Jobs {
  jobs: Job[];
  activeId: string | null;
  open: boolean;
  /** True from the first opening on, so the drawer can animate its own closing. */
  opened: boolean;
  /** Start and end as seen by this tab; jobs started elsewhere have no entry. */
  times: Record<string, JobTimes>;
  setOpen: (open: boolean) => void;
  select: (id: string) => void;
  start: (payload: ActionPayload) => Promise<void>;
  stop: (id: string) => Promise<void>;
}

const JobsContext = createContext<Jobs | null>(null);

export function useJobs() {
  const jobs = useContext(JobsContext);
  if (!jobs) throw new Error("useJobs needs a JobsProvider");
  return jobs;
}

export function jobTarget(job: Job) {
  return job.port ? String(job.port) : (job.ports ?? []).join(", ");
}

export function JobsProvider({ children }: { children: ReactNode }) {
  const client = useQueryClient();
  const [activeId, setActiveId] = useState<string | null>(null);
  const [open, setOpenState] = useState(false);
  const [opened, setOpened] = useState(false);
  const [times, setTimes] = useState<Record<string, JobTimes>>({});
  const { data: jobs } = useQuery({
    queryKey: ["jobs"],
    queryFn: async () => (await api<{ jobs?: Job[] }>("/api/jobs")).jobs ?? [],
    // Only the selected job streams, so polling is what notices the others finishing.
    refetchInterval: (query) =>
      query.state.data?.some((job) => job.status === "running") ? POLL_MS : false,
  });

  const putJob = useCallback(
    async (job: Job) => {
      // A poll already in flight would put the older state back.
      await client.cancelQueries({ queryKey: ["jobs"] });
      client.setQueryData<Job[]>(["jobs"], (old = []) =>
        old.some((item) => item.job_id === job.job_id)
          ? old.map((item) => (item.job_id === job.job_id ? job : item))
          : [job, ...old],
      );
    },
    [client],
  );

  useEffect(() => {
    if (!activeId) return;
    const stream = new EventSource(`/api/jobs/${encodeURIComponent(activeId)}/stream`);
    // The server replays the whole log on every connection, including reconnects.
    stream.addEventListener("open", () => clearJobLog(activeId));
    stream.addEventListener("log", (event) => appendJobLine(activeId, JSON.parse(event.data)));
    stream.addEventListener("done", (event) => {
      stream.close();
      void putJob(JSON.parse(event.data));
    });
    stream.addEventListener("error", () => {
      if (stream.readyState === EventSource.CLOSED) toast.error("Live output is unavailable");
    });
    return () => stream.close();
  }, [activeId, putJob]);

  const running = useRef(new Set<string>());
  useEffect(() => {
    for (const job of jobs ?? []) {
      if (job.status === "running") {
        running.current.add(job.job_id);
        continue;
      }
      if (!running.current.delete(job.job_id)) continue;
      setTimes((old) => {
        const seen = old[job.job_id];
        return seen ? { ...old, [job.job_id]: { ...seen, ended: Date.now() } } : old;
      });
      const name = `${actionLabel(job.action)} on ${jobTarget(job)}`;
      if (job.status === "done") toast.success(`${name} finished`);
      else if (job.status === "stopped") toast.info(`${name} was stopped`);
      else toast.error(`${name} failed (exit ${job.exit_code ?? "unknown"})`);
      if (job.port && CHANGES_STATUS.has(job.action)) void refreshPorts(client, [job.port]);
    }
  }, [jobs, client]);

  const start = useCallback(
    async (payload: ActionPayload) => {
      try {
        const res = await api<Job & { job?: Job }>("/api/actions", {
          method: "POST",
          body: payload,
        });
        const job = res.job ?? res;
        running.current.add(job.job_id);
        setTimes((old) => ({ ...old, [job.job_id]: { started: Date.now() } }));
        toast(`${actionLabel(job.action)} started on ${jobTarget(job)}`);
        await putJob(job);
        setActiveId(job.job_id);
        setOpenState(true);
        setOpened(true);
      } catch (err) {
        toast.error(`${actionLabel(payload.action)} did not start: ${errorText(err)}`);
      }
    },
    [putJob],
  );

  const stop = useCallback(async (id: string) => {
    try {
      await api(`/api/jobs/${encodeURIComponent(id)}/stop`, { method: "POST" });
    } catch (err) {
      toast.error(`The job was not stopped: ${errorText(err)}`);
    }
  }, []);

  const value = useMemo<Jobs>(
    () => ({
      jobs: jobs ?? [],
      activeId,
      open,
      opened,
      times,
      setOpen: (next) => {
        setOpenState(next);
        if (!next) return;
        setOpened(true);
        setActiveId((id) => id ?? jobs?.[0]?.job_id ?? null);
      },
      select: setActiveId,
      start,
      stop,
    }),
    [jobs, activeId, open, opened, times, start, stop],
  );
  return <JobsContext value={value}>{children}</JobsContext>;
}
