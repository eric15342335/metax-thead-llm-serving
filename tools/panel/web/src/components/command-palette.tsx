import { Command } from "cmdk";
import { type ReactNode, useEffect, useState } from "react";
import { ACTION_GROUPS, ACTIONS, type ActionId, actionLabel, nodePayload } from "../lib/actions";
import type { PanelNode } from "../lib/api";
import { useJobs } from "../lib/jobs";
import { TABS, type TabId } from "../lib/tabs";
import { THEMES, type Theme } from "../lib/theme";
import { CONFIRM_MS } from "./button";
import { Modal } from "./modal";

interface CommandPaletteProps {
  nodes: PanelNode[];
  selected: PanelNode | undefined;
  profile: string;
  onSelect: (port: number | null, tab?: TabId) => void;
  onDeploy: () => void;
  setTheme: (theme: Theme) => void;
  onClose: () => void;
}

export default function CommandPalette(props: CommandPaletteProps) {
  const { nodes, selected, profile, onSelect, onDeploy, setTheme, onClose } = props;
  const { start } = useJobs();
  const [armed, setArmed] = useState<ActionId | null>(null);
  useEffect(() => {
    if (!armed) return;
    const timer = setTimeout(() => setArmed(null), CONFIRM_MS);
    return () => clearTimeout(timer);
  }, [armed]);

  const then = (run: () => void) => () => {
    onClose();
    run();
  };

  function runAction(action: ActionId, port: number) {
    if (ACTIONS[action].confirm && armed !== action) {
      setArmed(action);
      return;
    }
    onClose();
    void start(nodePayload(action, port, profile));
  }

  return (
    <Modal
      bare
      title="Command palette"
      description="Find a node or run an action."
      onClose={onClose}
    >
      <Command label="Command palette">
        <Command.Input
          placeholder="Find a node, tab or action"
          className="h-12 w-full border-hairline-strong border-b bg-transparent px-4 text-[15px] outline-none placeholder:text-muted"
        />
        <Command.List label="Results" className="max-h-[50vh] overflow-y-auto p-2">
          <Command.Empty className="px-2 py-6 text-center text-muted">
            Nothing matches. Try a port or an action name.
          </Command.Empty>
          {/* Nodes come first, so Enter right after opening never runs an action. */}
          <Group heading="Nodes">
            <Item value="Fleet overview all nodes" onSelect={then(() => onSelect(null))}>
              Fleet overview
            </Item>
            {nodes.flatMap((node) =>
              TABS.map(({ id, label }) => (
                <Item
                  key={`${node.port} ${id}`}
                  value={`${node.label} ${node.port} ${label}`}
                  onSelect={then(() => onSelect(node.port, id))}
                >
                  {node.label}
                  <span className="text-muted">{label}</span>
                  <span className="ml-auto font-mono text-muted text-xs">{node.port}</span>
                </Item>
              )),
            )}
          </Group>
          {selected && (
            <Group heading={`Actions on ${selected.label}`}>
              {ACTION_GROUPS.flatMap((group) => group.actions).map((action) => (
                <Item
                  key={action}
                  value={`action ${actionLabel(action)}`}
                  onSelect={() => runAction(action, selected.port)}
                >
                  {armed === action ? (
                    <span className="font-medium text-err">
                      {ACTIONS[action].confirm}: select again
                    </span>
                  ) : (
                    actionLabel(action)
                  )}
                </Item>
              ))}
            </Group>
          )}
          <Group heading="Panel">
            <Item value="Deploy new" onSelect={then(onDeploy)}>
              Deploy new
            </Item>
            {THEMES.map((theme) => (
              <Item key={theme} value={`${theme} theme`} onSelect={then(() => setTheme(theme))}>
                Use {theme} theme
              </Item>
            ))}
          </Group>
        </Command.List>
      </Command>
    </Modal>
  );
}

function Group({ heading, children }: { heading: string; children: ReactNode }) {
  return (
    <Command.Group
      heading={heading}
      className="**:[[cmdk-group-heading]]:px-2 **:[[cmdk-group-heading]]:py-1.5 **:[[cmdk-group-heading]]:font-semibold **:[[cmdk-group-heading]]:text-muted **:[[cmdk-group-heading]]:text-xs"
    >
      {children}
    </Command.Group>
  );
}

interface ItemProps {
  value: string;
  onSelect: () => void;
  children: ReactNode;
}

function Item({ value, onSelect, children }: ItemProps) {
  return (
    <Command.Item
      value={value}
      onSelect={onSelect}
      className="flex h-9 cursor-pointer items-center gap-2 border-l-2 border-transparent px-2 data-[selected=true]:border-accent data-[selected=true]:bg-accent-soft"
    >
      {children}
    </Command.Item>
  );
}
