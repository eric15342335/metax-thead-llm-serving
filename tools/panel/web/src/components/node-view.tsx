import * as Tabs from "@radix-ui/react-tabs";
import { useQueryClient } from "@tanstack/react-query";
import { RefreshCw } from "lucide-react";
import * as m from "motion/react-m";
import { type ReactNode, useState } from "react";
import type { NodeStatus, PanelNode } from "../lib/api";
import { cn } from "../lib/cn";
import { refreshPorts } from "../lib/fleet";
import { TABS, type TabId } from "../lib/tabs";
import { ActionsTab } from "./actions-tab";
import { Button } from "./button";
import { KvSpecTab } from "./kv-spec-tab";
import { LogsTab } from "./logs-tab";
import { Motion } from "./motion";
import { OverviewTab } from "./overview-tab";
import { roleBadge } from "./pd-router-card";
import { Badge, embedLevel, Pill, sglangLevel, watchLevel } from "./status";

interface NodeViewProps {
  node: PanelNode;
  status: NodeStatus | undefined;
  tab: TabId;
  setTab: (tab: TabId) => void;
  profiles: string[];
  profile: string;
  setProfile: (profile: string) => void;
  runningProfile: string | null | undefined;
}

export default function NodeView(props: NodeViewProps) {
  const { node, status, tab, setTab, profiles, profile, setProfile, runningProfile } = props;
  const client = useQueryClient();
  const [refreshing, setRefreshing] = useState(false);
  const [sglang, sglangText] = sglangLevel(status);
  const [embed, embedText] = embedLevel(status);
  const [watch, watchText] = watchLevel(status);
  const [roleLevel, role] = roleBadge(status?.pd_role);

  async function refresh() {
    setRefreshing(true);
    await refreshPorts(client, [node.port]);
    setRefreshing(false);
  }

  return (
    // On Logs, min-h-0 down the chain lets the pane fill the viewport instead of growing to its
    // content. Other tabs keep their natural height, or they would collapse under the tab bar.
    <section className={cn("flex flex-1 flex-col gap-4", tab === "logs" && "min-h-0")}>
      <header className="glass grid gap-3 px-4 py-3 md:grid-cols-[1fr_auto] md:items-center">
        <div className="grid min-w-0 gap-2">
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
            <h1 className="font-semibold text-xl tracking-tight [overflow-wrap:anywhere]">
              {node.label}
            </h1>
            {role !== "-" && <Pill level={roleLevel}>{role}</Pill>}
            <Badge level={sglang}>{`SGLang ${sglangText}`}</Badge>
            <Badge level={embed}>{`Embed ${embedText}`}</Badge>
            <Badge level={watch}>{`Watch ${watchText}`}</Badge>
          </div>
          <dl className="flex flex-wrap gap-x-5 gap-y-1 text-xs">
            <Fact name="SSH port">{node.port}</Fact>
            {status?.hostname && <Fact name="Host">{status.hostname}</Fact>}
            {status?.eth0_ip && <Fact name="eth0">{status.eth0_ip}</Fact>}
            {typeof status?.latency_ms === "number" && (
              <Fact name="Latency">{`${status.latency_ms} ms`}</Fact>
            )}
            {status?.collected_utc && <Fact name="Read">{status.collected_utc}</Fact>}
          </dl>
        </div>
        <Button disabled={refreshing} onClick={() => void refresh()}>
          <RefreshCw aria-hidden="true" className={refreshing ? "size-4 animate-spin" : "size-4"} />
          {refreshing ? "Refreshing" : "Refresh"}
        </Button>
      </header>
      <Motion>
        <Tabs.Root
          value={tab}
          onValueChange={(value) => setTab(value as TabId)}
          className={cn("flex flex-1 flex-col", tab === "logs" && "min-h-0")}
        >
          <Tabs.List
            aria-label="Node sections"
            className="mb-4 flex overflow-x-auto border-hairline-strong border-b"
          >
            {TABS.map(({ id, label }) => (
              <Tabs.Trigger
                key={id}
                value={id}
                className="relative h-10 whitespace-nowrap px-4 text-muted transition-colors hover:bg-subtle hover:text-ink data-[state=active]:font-semibold data-[state=active]:text-ink"
              >
                {label}
                {tab === id && (
                  <m.span
                    layoutId="tab-underline"
                    transition={{ duration: 0.18 }}
                    className="absolute inset-x-0 -bottom-px h-0.5 bg-accent"
                  />
                )}
              </Tabs.Trigger>
            ))}
          </Tabs.List>
          <Tabs.Content value="overview">
            <OverviewTab port={node.port} status={status} profile={profile} />
          </Tabs.Content>
          <Tabs.Content value="kv-spec">
            <KvSpecTab port={node.port} />
          </Tabs.Content>
          <Tabs.Content value="actions">
            <ActionsTab
              port={node.port}
              profiles={profiles}
              profile={profile}
              setProfile={setProfile}
              runningProfile={runningProfile}
            />
          </Tabs.Content>
          <Tabs.Content value="logs" className="flex min-h-0 flex-1 flex-col">
            <LogsTab port={node.port} profile={profile} />
          </Tabs.Content>
        </Tabs.Root>
      </Motion>
    </section>
  );
}

function Fact({ name, children }: { name: string; children: ReactNode }) {
  return (
    <div className="flex items-baseline gap-1.5">
      <dt className="text-muted">{name}</dt>
      <dd className="font-mono text-ink">{children}</dd>
    </div>
  );
}
