import { useQueryClient } from "@tanstack/react-query";
import { HardDrive } from "lucide-react";
import { useState } from "react";
import { toast } from "sonner";
import { errorText, type NodeStatus, type RamKeeper, stopRamKeeper } from "../lib/api";
import { refreshPorts } from "../lib/fleet";
import { fmtNum } from "../lib/format";
import { ConfirmButton } from "./button";
import { Pill } from "./status";

/** True when the keeper holds the checkpoint the live server was started from. */
function serving(keeper: RamKeeper, status: NodeStatus) {
  const names = [status.sglang?.model, status.sglang?.profile].filter(Boolean);
  return status.sglang?.up === true && names.some((name) => name === keeper.name);
}

export function RamKeepers({ port, status }: { port: number; status: NodeStatus }) {
  const keepers = status.ram_keepers ?? [];
  return (
    <section aria-labelledby="ram-keepers-title" className="glass grid gap-3 p-4">
      <div className="grid gap-0.5">
        <h2 id="ram-keepers-title" className="flex items-center gap-2 font-semibold">
          <HardDrive aria-hidden="true" className="size-4 text-muted" />
          RAM stage keepers
          <span className="font-mono font-normal text-muted text-xs">{keepers.length}</span>
        </h2>
        <p className="text-muted">
          Each keeper holds one checkpoint in RAM. Stop only the one you name; the others keep
          running.
        </p>
      </div>
      {keepers.length === 0 ? (
        <p className="border border-hairline border-dashed px-3 py-4 text-muted">
          No ram_stage.py process is alive on this node.
        </p>
      ) : (
        <ul className="grid gap-2">
          {keepers.map((keeper) => (
            <Keeper key={keeper.pid} port={port} keeper={keeper} inUse={serving(keeper, status)} />
          ))}
        </ul>
      )}
    </section>
  );
}

function Keeper({ port, keeper, inUse }: { port: number; keeper: RamKeeper; inUse: boolean }) {
  const client = useQueryClient();
  const [busy, setBusy] = useState(false);
  const size = keeper.size_bytes ? `${fmtNum(keeper.size_bytes / 1024 ** 3, 1)} GiB` : "unknown";

  async function stop() {
    setBusy(true);
    try {
      const result = await stopRamKeeper(port, keeper.pid);
      if (result.stopped) toast.success(`Stopped keeper ${result.name} (PID ${result.pid})`);
      else toast.info(`Keeper ${result.name} (PID ${result.pid}) was already gone`);
      await refreshPorts(client, [port]);
    } catch (err) {
      toast.error(`Keeper ${keeper.name} was not stopped: ${errorText(err)}`);
    } finally {
      setBusy(false);
    }
  }

  return (
    <li className="grid gap-3 border border-hairline bg-field p-3 sm:grid-cols-[1fr_auto] sm:items-center">
      <div className="grid min-w-0 gap-1">
        <div className="flex flex-wrap items-center gap-2">
          <span className="font-semibold [overflow-wrap:anywhere]">{keeper.name}</span>
          {inUse && <Pill level="warn">Serving model</Pill>}
        </div>
        <dl className="grid gap-x-4 gap-y-0.5 text-xs sm:grid-cols-[auto_1fr]">
          <dt className="text-muted">Path</dt>
          <dd className="font-mono [overflow-wrap:anywhere]">{keeper.path || "not reported"}</dd>
          <dt className="text-muted">Size</dt>
          <dd className="font-mono">{size}</dd>
          <dt className="text-muted">PID</dt>
          <dd className="font-mono">{keeper.pid}</dd>
        </dl>
        {inUse && (
          <p className="text-warn text-xs">
            The running server was started from this checkpoint. Keep it alive while it serves.
          </p>
        )}
      </div>
      <ConfirmButton
        tone="danger"
        disabled={busy}
        title={`Stop RAM keeper ${keeper.name} (PID ${keeper.pid})?`}
        description={
          inUse
            ? "The running server was started from this checkpoint. Stopping its keeper frees the RAM copy; the other keepers keep running."
            : "This frees its RAM copy of the checkpoint. The other keepers keep running."
        }
        confirmLabel={`Confirm stop PID ${keeper.pid}`}
        onConfirm={() => void stop()}
      >
        {busy ? "Stopping" : "Stop keeper"}
        <span className="sr-only">{` ${keeper.name} (PID ${keeper.pid})`}</span>
      </ConfirmButton>
    </li>
  );
}
