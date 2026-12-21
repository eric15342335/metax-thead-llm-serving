import type { ColumnDef } from "@tanstack/react-table";
import { useMemo } from "react";
import type { NodeStatus, PanelNode } from "../lib/api";
import type { Statuses } from "../lib/fleet";
import { fmtNum, shortProfile } from "../lib/format";
import { useJobs } from "../lib/jobs";
import { Button, ConfirmButton } from "./button";
import { DataTable } from "./data-table";
import { Field, Select } from "./fields";
import { PdRouterCard, roleBadge } from "./pd-router-card";
import { Badge, embedLevel, Meter, Pill, requestText, sglangLevel, watchLevel } from "./status";

interface FleetRow {
  node: PanelNode;
  status: NodeStatus | undefined;
}

const NUMERIC = ["port", "requests", "hbm", "ram"];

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

function columnsFor(onSelect: (port: number) => void): ColumnDef<FleetRow>[] {
  return [
    {
      ...value("node", "Node", ({ node }) => node.label),
      cell: ({ row: { original } }) => (
        // The button covers its whole row, so a click anywhere on the row opens the node.
        <button
          type="button"
          className="max-w-56 text-left font-semibold [overflow-wrap:anywhere] after:absolute after:inset-0"
          onClick={() => onSelect(original.node.port)}
        >
          {original.node.label}
        </button>
      ),
    },
    {
      ...value("port", "Port", ({ node }) => node.port),
      cell: ({ row: { original } }) => (
        <span className="font-mono text-xs tabular-nums">{original.node.port}</span>
      ),
    },
    {
      ...value("role", "Role", ({ status }) => status?.pd_role),
      cell: ({ row: { original } }) => {
        const [level, text] = roleBadge(original.status?.pd_role);
        return <Pill level={level}>{text}</Pill>;
      },
    },
    {
      ...value("eth0_ip", "eth0 IP", ({ status }) => status?.eth0_ip),
      cell: ({ row: { original } }) => (
        <span className="font-mono text-xs tabular-nums">
          {original.status?.eth0_ip || <span className="text-muted">-</span>}
        </span>
      ),
    },
    {
      ...value("sglang", "SGLang", ({ status }) => sglangLevel(status)[1]),
      cell: ({ row: { original } }) => {
        const [level, text] = sglangLevel(original.status);
        return <Badge level={level}>{text}</Badge>;
      },
    },
    {
      ...value("embed", "Embed", ({ status }) => embedLevel(status)[1]),
      cell: ({ row: { original } }) => {
        const [level, text] = embedLevel(original.status);
        return <Badge level={level}>{text}</Badge>;
      },
    },
    {
      ...value("watch", "Watch", ({ status }) => watchLevel(status)[1]),
      cell: ({ row: { original } }) => {
        const [level, text] = watchLevel(original.status);
        return <Badge level={level}>{text}</Badge>;
      },
    },
    {
      ...value("model", "Model", ({ status }) => status?.sglang?.model),
      cell: ({ row: { original } }) => <ModelCell status={original.status} />,
    },
    {
      ...value("profile", "Profile", ({ status }) => status?.sglang?.profile),
      cell: ({ row: { original } }) => <ProfileCell status={original.status} />,
    },
    {
      ...value("requests", "Req (run/q)", ({ status }) => status?.sglang?.running_reqs),
      cell: ({ row: { original } }) => requestText(original.status),
    },
    {
      ...value("hbm", "HBM", ({ status }) => status?.hbm?.used_gib_avg),
      cell: ({ row: { original } }) => <HbmCell hbm={original.status?.hbm} />,
    },
    {
      ...value("ram", "RAM free", ({ status }) => status?.ram?.free_gib),
      cell: ({ row: { original } }) => <RamCell ram={original.status?.ram} />,
    },
    {
      ...value("governor", "Governor", ({ status }) => status?.governor),
      cell: ({ row: { original } }) => original.status?.governor || "-",
    },
    {
      ...value("keepers", "RAM keepers", ({ status }) => status?.ram_keepers?.length),
      cell: ({ row: { original } }) => <KeeperCell status={original.status} />,
    },
  ];
}

function ModelCell({ status }: Pick<FleetRow, "status">) {
  if (status && !status.reachable) {
    const error = status.error || "SSH failed";
    return (
      <span
        title={error}
        className="block max-w-72 whitespace-normal text-err [overflow-wrap:anywhere]"
      >
        {error}
      </span>
    );
  }
  return (
    <span className="whitespace-nowrap font-mono text-xs">{status?.sglang?.model || "-"}</span>
  );
}

function ProfileCell({ status }: Pick<FleetRow, "status">) {
  if (status && !status.reachable) return <span className="text-muted">-</span>;
  const profile = status?.sglang?.profile;
  if (!profile) return <span className="text-muted">-</span>;
  return (
    <span
      className="inline-block max-w-52 truncate whitespace-nowrap font-mono text-xs"
      title={profile}
    >
      {shortProfile(profile)}
    </span>
  );
}

function HbmCell({ hbm }: { hbm: NodeStatus["hbm"] | undefined }) {
  const used = hbm?.used_gib_avg ?? null;
  if (!hbm || used === null) return <span className="text-muted">-</span>;
  return (
    <span className="inline-grid w-28 gap-1 whitespace-nowrap text-xs tabular-nums">
      <span>
        {fmtNum(used, 1)}/{fmtNum(hbm.total_gib_avg)} GiB ({hbm.gpus})
      </span>
      <Meter percent={hbm.total_gib_avg ? (used / hbm.total_gib_avg) * 100 : 0} />
    </span>
  );
}

function RamCell({ ram }: { ram: NodeStatus["ram"] | undefined }) {
  const free = ram?.free_gib ?? null;
  if (!ram || free === null) return <span className="text-muted">-</span>;
  return (
    <span className="inline-grid w-24 gap-1 whitespace-nowrap text-xs tabular-nums">
      <span>{fmtNum(free, 1)} GiB</span>
      {ram.max_gib ? <Meter percent={(1 - free / ram.max_gib) * 100} /> : null}
    </span>
  );
}

function KeeperCell({ status }: Pick<FleetRow, "status">) {
  if (!status?.reachable) return "-";
  if (!status.ram_keepers?.length) return "none";
  return (
    <span className="font-mono text-xs">
      {status.ram_keepers.map((keeper) => `${keeper.name}:${keeper.pid}`).join(", ")}
    </span>
  );
}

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
            {`${nodes.length} nodes · ${up} serving · ${meta}`}
          </p>
        </div>
        <Field id="auto-refresh" label="Auto-refresh" className="flex items-center gap-2">
          <Select
            id="auto-refresh"
            value={String(refreshMs || 0)}
            onChange={(event) => setRefreshMs(Number(event.target.value) || false)}
          >
            <option value="0">Off</option>
            <option value="10000">10s</option>
            <option value="30000">30s</option>
          </Select>
        </Field>
        <Button
          disabled={!ports.length}
          onClick={() => void start({ action: "pull_logs_dry", ports })}
        >
          Pull logs (dry run)
        </Button>
        <ConfirmButton
          disabled={!ports.length}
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
        empty={loading ? "Loading nodes" : "No nodes yet. Choose Add port to register one."}
      />
      <PdRouterCard nodes={nodes} statuses={statuses} />
    </section>
  );
}
