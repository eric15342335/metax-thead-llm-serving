import type { ActionId } from "../lib/actions";
import type { NodeStatus } from "../lib/api";
import { fmtNum, stripAnsi } from "../lib/format";
import { useJobLog } from "../lib/job-logs";
import { useJobs } from "../lib/jobs";
import { ActionButton } from "./action-button";
import { OutputText } from "./fields";
import { RamKeepers } from "./ram-keepers";
import { Meter, Notice } from "./status";

const QUICK: ActionId[] = ["status", "test", "start", "restart", "stop", "abort_all"];

interface Metric {
  label: string;
  value: string;
  note?: string;
  percent?: number;
}

function metricsOf(status: NodeStatus): Metric[] {
  const { sglang, hbm, ram, governor } = status;
  const running = sglang?.running_reqs ?? null;
  const hbmUsed = hbm?.used_gib_avg ?? null;
  const ramFree = ram?.free_gib ?? null;
  return [
    {
      label: "Model",
      value: sglang?.model || "none",
      note: sglang?.up ? "Port 8000 healthy" : "Port 8000 down",
    },
    {
      label: "Profile",
      value: sglang?.profile || "none",
      note: sglang?.profile ? "From dsctl launch record" : "Not a dsctl launch",
    },
    {
      label: "Requests",
      value:
        running === null ? "not running" : `${running} running, ${sglang?.queue_reqs ?? 0} queued`,
      note: status.embed?.up ? "Embedding port 8001 healthy" : "Embedding port 8001 down",
    },
    {
      label: "HBM, average per GPU",
      value:
        hbmUsed === null
          ? "unavailable"
          : `${fmtNum(hbmUsed, 1)} / ${fmtNum(hbm?.total_gib_avg, 1)} GiB`,
      note: hbm?.gpus ? `${hbm.gpus} GPUs, ${fmtNum(hbm.pct, 1, "?")}% used` : undefined,
      percent:
        hbmUsed !== null && hbm?.total_gib_avg ? (hbmUsed / hbm.total_gib_avg) * 100 : undefined,
    },
    {
      label: "Cgroup RAM",
      value: ramFree === null ? "unavailable" : `${fmtNum(ramFree, 1)} GiB free`,
      note: ram?.max_gib
        ? `${fmtNum(ram.current_gib, 1)} / ${fmtNum(ram.max_gib, 1)} GiB used`
        : undefined,
      percent: ramFree !== null && ram?.max_gib ? (1 - ramFree / ram.max_gib) * 100 : undefined,
    },
    {
      label: "Watchdog",
      value: status.watch
        ? status.watch.running
          ? `running (PID ${status.watch.pid})`
          : status.watch.stopped
            ? "stopped"
            : "not running"
        : "unknown",
      note: status.watch?.running
        ? "Auto-restarts on /health failure"
        : status.watch?.stopped
          ? "logs/stopped sentinel is present"
          : "Run start or deploy.sh to enable",
    },
    { label: "CPU governor", value: governor || "unavailable" },
    {
      label: "RAM stage keepers",
      value: String(status.ram_keepers?.length ?? 0),
      note: status.ram_keepers?.length ? "Listed with stop controls below" : "None alive",
    },
  ];
}

interface OverviewTabProps {
  port: number;
  status: NodeStatus | undefined;
  profile: string;
}

export function OverviewTab({ port, status, profile }: OverviewTabProps) {
  const { jobs } = useJobs();
  const statusJob = jobs.find((job) => job.action === "status" && job.port === port);
  const { lines } = useJobLog(statusJob?.job_id);
  return (
    <div className="grid grid-cols-1 gap-5">
      {!status && <p className="text-muted">Not checked yet. Choose Refresh to read this node.</p>}
      {status && !status.reachable && (
        <Notice>{`Cannot reach this node: ${status.error || "SSH failed"}`}</Notice>
      )}
      {status?.reachable && (
        <dl className="glass grid gap-px bg-hairline sm:grid-cols-2 xl:grid-cols-4">
          {metricsOf(status).map(({ label, value, note, percent }) => (
            <div key={label} className="grid min-w-0 content-start gap-1 bg-glass-strong px-4 py-3">
              <dt className="text-muted text-xs">{label}</dt>
              <dd className="font-medium font-mono text-[15px] [overflow-wrap:anywhere]">
                {value}
              </dd>
              {percent !== undefined && (
                <dd className="my-0.5">
                  <Meter percent={percent} />
                </dd>
              )}
              {note && <dd className="text-muted text-xs [overflow-wrap:anywhere]">{note}</dd>}
            </div>
          ))}
        </dl>
      )}
      <section aria-label="Quick actions" className="flex flex-wrap gap-2">
        {QUICK.map((action) => (
          <ActionButton key={action} action={action} port={port} profile={profile} />
        ))}
      </section>
      {status?.reachable && <RamKeepers port={port} status={status} />}
      <section className="glass grid gap-2 p-4">
        <h2 className="font-semibold">dsctl.sh status</h2>
        {lines.length > 0 ? (
          <OutputText
            label="dsctl.sh status output"
            text={stripAnsi(lines.join("\n"))}
            className="h-64"
          />
        ) : (
          <p className="text-muted">Choose Status to run it. The output appears here.</p>
        )}
      </section>
    </div>
  );
}
