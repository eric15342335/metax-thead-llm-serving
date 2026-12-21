import type { ColumnDef } from "@tanstack/react-table";
import { type ReactNode, useMemo } from "react";
import type { NodeStatus, PanelNode } from "../lib/api";
import type { Statuses } from "../lib/fleet";
import { fmtNum, shortProfile } from "../lib/format";
import { useJobs } from "../lib/jobs";
import { Button, ConfirmButton } from "./button";
import { DataTable } from "./data-table";
import { Field, Select } from "./fields";
import { PdRouterCard, roleBadge } from "./pd-router-card";
import {
  Badge,
  embedLevel,
  type Level,
  Meter,
  Pill,
  requestText,
  sglangLevel,
  watchLevel,
} from "./status";
import { Tip } from "./tooltip";

interface FleetRow {
  node: PanelNode;
  status: NodeStatus | undefined;
}

const NUMERIC = ["requests"];

/** Nodes without a value sort last in both directions. */
function value(
  id: string,
  header: string,
  read: (row: FleetRow) => string | number | null | undefined,
) {
  return {
    id,
    header,
    accessorFn: (row: FleetRow) => read(row) ?? undefined,
    sortUndefined: "last",
  } as const;
}

/** Six two- or three-line columns instead of fourteen, so the table fits 1280px without scrolling. */
function columnsFor(onSelect: (port: number) => void): ColumnDef<FleetRow>[] {
  return [
    {
      ...value("node", "Node", ({ node }) => node.label),
      cell: ({ row: { original } }) => <NodeCell row={original} onSelect={onSelect} />,
    },
    {
      ...value("health", "Health", ({ status }) => sglangLevel(status)[1]),
      cell: ({ row: { original } }) => <HealthCell status={original.status} />,
    },
    {
      ...value("model", "Model", ({ status }) => status?.sglang?.model),
      cell: ({ row: { original } }) => <ModelCell status={original.status} />,
    },
    {
      ...value("requests", "Requests", ({ status }) => status?.sglang?.running_reqs),
      cell: ({ row: { original } }) => (
        <span className="grid gap-1">
          <span className="font-mono">{requestText(original.status)}</span>
          <span className="text-muted text-xs">run/queue</span>
        </span>
      ),
    },
    {
      ...value("memory", "Memory", ({ status }) => status?.hbm?.used_gib_avg),
      cell: ({ row: { original } }) => <MemoryCell status={original.status} />,
    },
    {
      ...value("host", "Host", ({ status }) => status?.governor),
      cell: ({ row: { original } }) => <HostCell status={original.status} />,
    },
  ];
}

const NONE = <span className="text-muted">-</span>;

/** Name and role on the first line, the SSH port and eth0 address under it. */
function NodeCell({ row, onSelect }: { row: FleetRow; onSelect: (port: number) => void }) {
  const { node, status } = row;
  const [level, role] = roleBadge(status?.pd_role);
  return (
    <div className="grid gap-1">
      <div className="flex items-center gap-2">
        {/* The button covers its whole row, so a click anywhere on the row opens the node. */}
        <button
          type="button"
          className="max-w-48 whitespace-normal text-left font-semibold [overflow-wrap:anywhere] after:absolute after:inset-0"
          onClick={() => onSelect(node.port)}
        >
          {node.label}
        </button>
        {role !== "-" && <Pill level={level}>{role}</Pill>}
      </div>
      <span className="font-mono text-muted text-xs">
        {node.port} / {status?.eth0_ip || "no eth0"}
      </span>
    </div>
  );
}

/** A small label column beside a value column, shared by the stacked cells. */
function Facts({ children }: { children: ReactNode }) {
  return (
    <dl className="grid grid-cols-[auto_auto] items-center justify-start gap-x-2.5 gap-y-1 text-xs">
      {children}
    </dl>
  );
}

function Fact({ name, children }: { name: string; children: ReactNode }) {
  return (
    <div className="contents">
      <dt className="text-muted">{name}</dt>
      <dd>{children}</dd>
    </div>
  );
}

function HealthCell({ status }: Pick<FleetRow, "status">) {
  const rows: [string, [Level, string]][] = [
    ["SGLang", sglangLevel(status)],
    ["Embed", embedLevel(status)],
    ["Watch", watchLevel(status)],
  ];
  return (
    <Facts>
      {rows.map(([name, [level, text]]) => (
        <Fact key={name} name={name}>
          <Badge level={level}>{text}</Badge>
        </Fact>
      ))}
    </Facts>
  );
}

function ModelCell({ status }: Pick<FleetRow, "status">) {
  if (status && !status.reachable) {
    return (
      <span className="block whitespace-normal text-err [overflow-wrap:anywhere]">
        {status.error || "SSH failed"}
      </span>
    );
  }
  const model = status?.sglang?.model;
  const profile = status?.sglang?.profile;
  const short = profile && shortProfile(profile);
  return (
    <div className="grid min-w-0 gap-1">
      <span className="truncate font-mono text-sm">{model || "-"}</span>
      {profile ? (
        <Tip content={`Profile: ${profile}`}>
          {/* Above the row's click target, so the full name shows on hover. */}
          <span className="relative z-10 w-fit max-w-full truncate font-mono text-muted text-xs">
            <span aria-hidden={short !== profile}>{short}</span>
            {short !== profile && <span className="sr-only">{profile}</span>}
          </span>
        </Tip>
      ) : (
        <span className="text-muted text-xs">no dsctl profile</span>
      )}
    </div>
  );
}

function MemoryCell({ status }: Pick<FleetRow, "status">) {
  const hbm = status?.hbm;
  const used = hbm?.used_gib_avg ?? null;
  const ram = status?.ram;
  const free = ram?.free_gib ?? null;
  return (
    <Facts>
      <Fact name="HBM">
        {hbm && used !== null ? (
          <span className="grid w-28 gap-1">
            <span>
              {fmtNum(used, 1)}/{fmtNum(hbm.total_gib_avg)} GiB ({hbm.gpus})
            </span>
            <Meter percent={hbm.total_gib_avg ? (used / hbm.total_gib_avg) * 100 : 0} />
          </span>
        ) : (
          NONE
        )}
      </Fact>
      <Fact name="RAM">
        {ram && free !== null ? (
          <span className="grid w-28 gap-1">
            <span>{fmtNum(free, 1)} GiB free</span>
            {ram.max_gib ? <Meter percent={(1 - free / ram.max_gib) * 100} /> : null}
          </span>
        ) : (
          NONE
        )}
      </Fact>
    </Facts>
  );
}

function HostCell({ status }: Pick<FleetRow, "status">) {
  if (!status?.reachable) return NONE;
  const keepers = (status.ram_keepers ?? [])
    .map((keeper) => `${keeper.name} (PID ${keeper.pid})`)
    .join(", ");
  return (
    <Facts>
      <Fact name="Governor">{status.governor || NONE}</Fact>
      <Fact name="Keepers">
        {keepers ? (
          <Tip content={keepers}>
            {/* Above the row's click target, so the list shows on hover. */}
            <span className="relative z-10 font-mono underline decoration-dotted underline-offset-2">
              {status.ram_keepers?.length}
              <span className="sr-only">{`: ${keepers}`}</span>
            </span>
          </Tip>
        ) : (
          "none"
        )}
      </Fact>
    </Facts>
  );
}

const REFRESH_OPTIONS = [
  { value: "0", label: "Off" },
  { value: "10000", label: "10s" },
  { value: "30000", label: "30s" },
];

interface FleetViewProps {
  nodes: PanelNode[];
  loading: boolean;
  statuses: Statuses;
  refreshing: boolean;
  updatedAt: number;
  refreshMs: number | false;
  setRefreshMs: (ms: number | false) => void;
  onSelect: (port: number) => void;
}

export function FleetView(props: FleetViewProps) {
  const { nodes, loading, statuses, refreshing, updatedAt, refreshMs, setRefreshMs, onSelect } =
    props;
  const { start } = useJobs();
  const columns = useMemo(() => columnsFor(onSelect), [onSelect]);
  const rows = useMemo(
    () => nodes.map((node) => ({ node, status: statuses[node.port] })),
    [nodes, statuses],
  );
  const ports = nodes.map((node) => node.port);
  let meta = updatedAt ? `Updated ${new Date(updatedAt).toLocaleTimeString()}` : "Not checked yet";
  if (refreshing) meta = "Refreshing";
  const up = nodes.filter((node) => statuses[node.port]?.sglang?.up).length;

  return (
    <section className="grid grid-cols-1 gap-4">
      <header className="glass flex flex-wrap items-center gap-x-3 gap-y-2 px-4 py-3">
        <div className="mr-auto grid gap-0.5">
          <h1 className="font-semibold text-xl tracking-tight">Fleet</h1>
          <p aria-live="polite" className="font-mono text-muted text-xs">
            {`${nodes.length} nodes, ${up} serving, ${meta}`}
          </p>
        </div>
        <Field id="auto-refresh" label="Auto-refresh" className="flex items-center gap-2">
          <Select
            id="auto-refresh"
            className="w-24"
            value={String(refreshMs || 0)}
            onValueChange={(next) => setRefreshMs(Number(next) || false)}
            options={REFRESH_OPTIONS}
          />
        </Field>
        <Button
          disabled={!ports.length}
          onClick={() => void start({ action: "pull_logs_dry", ports })}
        >
          Pull logs (dry run)
        </Button>
        <ConfirmButton
          disabled={!ports.length}
          title={`Pull logs from all ${ports.length} nodes?`}
          description="Copies the request logs of every node to this computer."
          confirmLabel="Confirm pull"
          onConfirm={() => void start({ action: "pull_logs_apply", ports })}
        >
          Pull logs (apply)
        </ConfirmButton>
      </header>
      <DataTable
        label="All nodes"
        columns={columns}
        rows={rows}
        numeric={NUMERIC}
        grow="model"
        empty={loading ? "Loading nodes" : "No nodes yet. Choose Add port to register one."}
      />
      <PdRouterCard nodes={nodes} statuses={statuses} />
    </section>
  );
}
