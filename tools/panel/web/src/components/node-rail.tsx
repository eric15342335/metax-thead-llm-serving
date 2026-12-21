import { Plus, X } from "lucide-react";
import { type FormEvent, useState } from "react";
import { toast } from "sonner";
import { errorText, type PanelNode } from "../lib/api";
import { cn } from "../lib/cn";
import type { Statuses } from "../lib/fleet";
import { Button } from "./button";
import { Input, PortInput, readNodeForm } from "./fields";
import { Dot, nodeLevel, requestText } from "./status";

interface NodeRailProps {
  nodes: PanelNode[];
  statuses: Statuses;
  selected: number | null;
  open: boolean;
  onSelect: (port: number | null) => void;
  addNode: (port: number, label: string) => Promise<void>;
  removeNode: (port: number) => Promise<void>;
}

const ITEM = "flex min-w-0 min-h-8 flex-1 items-center gap-2 rounded-md px-2 py-1.5 text-left transition-colors";

export function NodeRail(props: NodeRailProps) {
  const { nodes, statuses, selected, open, onSelect, addNode, removeNode } = props;

  async function remove(node: PanelNode) {
    try {
      await removeNode(node.port);
      if (selected === node.port) onSelect(null);
      toast(`Removed ${node.label}`);
    } catch (err) {
      toast.error(`${node.label} was not removed: ${errorText(err)}`);
    }
  }

  return (
    <nav
      aria-label="Nodes"
      className={cn(
        "max-h-1/2 w-full shrink-0 flex-col gap-1 overflow-y-auto border-b border-hairline bg-surface p-2 md:flex md:max-h-none md:w-56 md:border-r md:border-b-0",
        open ? "flex" : "hidden",
      )}
    >
      <button
        type="button"
        aria-current={selected === null ? "page" : undefined}
        onClick={() => onSelect(null)}
        className={cn(
          ITEM,
          "flex-none text-xs hover:bg-subtle",
          selected === null && "bg-subtle font-semibold text-ink",
        )}
      >
        All nodes
        <span className="ml-auto font-mono text-muted tabular-nums">{nodes.length}</span>
      </button>
      <ul className="flex flex-col gap-0.5">
        {nodes.map((node) => {
          const status = statuses[node.port];
          const [level, text] = nodeLevel(status);
          const active = selected === node.port;
          return (
            <li
              key={node.port}
              className={cn(
                "flex items-center rounded-md border border-transparent transition-colors hover:bg-subtle/80",
                active && "border-hairline-strong bg-subtle",
              )}
            >
              <button
                type="button"
                aria-current={active ? "page" : undefined}
                onClick={() => onSelect(node.port)}
                className={ITEM}
              >
                <Dot level={level} />
                <span className="min-w-0 flex-1 leading-tight">
                  <span className={cn("block truncate text-[13px]", active && "font-semibold")}>
                    {node.label}
                  </span>
                  <span className="block font-mono text-[11px] text-muted tabular-nums">
                    {node.port}
                  </span>
                </span>
                <span className="sr-only">{text}, requests running and queued</span>
                <span className="font-mono text-[11px] text-muted tabular-nums">
                  {requestText(status)}
                </span>
              </button>
              <Button
                tone="ghost"
                className="mr-0.5 size-8 px-0 text-muted hover:bg-err-soft hover:text-err"
                aria-label={`Remove ${node.label}`}
                title={`Remove ${node.label}`}
                onClick={() => void remove(node)}
              >
                <X aria-hidden="true" className="size-3.5" />
              </Button>
            </li>
          );
        })}
      </ul>
      <AddNode addNode={addNode} />
    </nav>
  );
}

function AddNode({ addNode }: Pick<NodeRailProps, "addNode">) {
  const [open, setOpen] = useState(false);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const { port, label } = readNodeForm(event.currentTarget);
    try {
      await addNode(port, label);
      setOpen(false);
      toast.success(`Added ${label || port}`);
    } catch (err) {
      toast.error(`The node was not added: ${errorText(err)}`);
    }
  }

  if (!open)
    return (
      <Button tone="ghost" className="justify-start px-2 text-muted" onClick={() => setOpen(true)}>
        <Plus aria-hidden="true" className="size-3.5" />
        Add port
      </Button>
    );
  return (
    <form onSubmit={submit} className="grid gap-2 rounded-md border p-2">
      <PortInput aria-label="SSH port" placeholder="Port" ref={(input) => input?.focus()} />
      <Input name="label" aria-label="Label" maxLength={64} placeholder="Label (optional)" />
      <div className="flex gap-2">
        <Button type="submit" tone="primary">
          Add
        </Button>
        <Button onClick={() => setOpen(false)}>Cancel</Button>
      </div>
    </form>
  );
}
