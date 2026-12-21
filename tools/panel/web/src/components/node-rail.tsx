import { LayoutGrid, Plus, X } from "lucide-react";
import { type FormEvent, useState } from "react";
import { toast } from "sonner";
import { errorText, type PanelNode } from "../lib/api";
import { cn } from "../lib/cn";
import type { Statuses } from "../lib/fleet";
import { Button } from "./button";
import { Input, PortInput, readNodeForm } from "./fields";
import { roleBadge } from "./pd-router-card";
import { ScrollArea } from "./scroll-area";
import { Dot, nodeLevel, requestText } from "./status";
import { Tip } from "./tooltip";

interface NodeRailProps {
  nodes: PanelNode[];
  statuses: Statuses;
  selected: number | null;
  open: boolean;
  onSelect: (port: number | null) => void;
  addNode: (port: number, label: string) => Promise<void>;
  removeNode: (port: number) => Promise<void>;
}

const ITEM =
  "flex min-h-10 min-w-0 flex-1 items-start gap-2.5 px-2.5 py-2 text-left transition-colors";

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
        "glass max-h-1/2 w-full shrink-0 flex-col border-x-0 border-t-0 md:flex md:max-h-none md:w-56 md:border-r md:border-b-0",
        open ? "flex" : "hidden",
      )}
    >
      <ScrollArea
        className="min-h-0 flex-1"
        viewportClassName="[&>div]:grid [&>div]:gap-2 [&>div]:p-2"
      >
        <button
          type="button"
          aria-current={selected === null ? "page" : undefined}
          onClick={() => onSelect(null)}
          className={cn(
            ITEM,
            "flex-none items-center border border-transparent hover:bg-subtle",
            selected === null && "border-accent-line bg-accent-soft font-semibold",
          )}
        >
          <LayoutGrid aria-hidden="true" className="size-4 text-muted" />
          Fleet overview
          <span className="ml-auto font-mono text-muted text-xs">{nodes.length}</span>
        </button>
        <h2 className="px-2.5 pt-1 font-semibold text-muted text-xs">Nodes</h2>
        <ul className="flex flex-col">
          {nodes.map((node) => {
            const status = statuses[node.port];
            const [level, text] = nodeLevel(status);
            const [, role] = roleBadge(status?.pd_role);
            const active = selected === node.port;
            return (
              <li
                key={node.port}
                className={cn(
                  "group relative flex items-start border-l-2 border-transparent transition-colors hover:bg-subtle",
                  active && "border-l-accent bg-accent-soft",
                )}
              >
                <button
                  type="button"
                  aria-current={active ? "page" : undefined}
                  onClick={() => onSelect(node.port)}
                  className={ITEM}
                >
                  <Dot level={level} className="mt-1" />
                  <span className="min-w-0 flex-1 leading-snug">
                    {/* Long labels wrap instead of being cut, so every name stays readable. */}
                    <span
                      className={cn("block [overflow-wrap:anywhere]", active && "font-semibold")}
                    >
                      {node.label}
                    </span>
                    <span className="mt-0.5 flex items-center gap-2 font-mono text-muted text-xs">
                      {node.port}
                      {role !== "-" && (
                        <span className="border border-hairline-strong px-1 text-ink">{role}</span>
                      )}
                    </span>
                  </span>
                  <span className="sr-only">{text}, requests running and queued</span>
                  <span className="mt-0.5 font-mono text-muted text-xs">{requestText(status)}</span>
                </button>
                <Tip content={`Remove ${node.label} from the panel`}>
                  <Button
                    tone="ghost"
                    size="icon-sm"
                    className="mt-1 mr-1 text-muted hover:border-err-line hover:bg-err-soft hover:text-err"
                    aria-label={`Remove ${node.label}`}
                    onClick={() => void remove(node)}
                  >
                    <X aria-hidden="true" className="size-4" />
                  </Button>
                </Tip>
              </li>
            );
          })}
        </ul>
        <AddNode addNode={addNode} />
      </ScrollArea>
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
      <Button
        tone="ghost"
        className="justify-start border-dashed border-hairline-strong px-2.5 text-muted hover:text-ink"
        onClick={() => setOpen(true)}
      >
        <Plus aria-hidden="true" className="size-4" />
        Add port
      </Button>
    );
  return (
    <form
      onSubmit={submit}
      className="grid min-w-0 gap-2 border border-hairline-strong bg-field p-2"
    >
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
