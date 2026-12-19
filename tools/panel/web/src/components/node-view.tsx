import * as Tabs from "@radix-ui/react-tabs";
import { useQueryClient } from "@tanstack/react-query";
import * as m from "motion/react-m";
import { useState } from "react";
import type { NodeStatus, PanelNode } from "../lib/api";
import { refreshPorts } from "../lib/fleet";
import { TABS, type TabId } from "../lib/tabs";
import { ActionsTab } from "./actions-tab";
import { Button } from "./button";
import { KvSpecTab } from "./kv-spec-tab";
import { LogsTab } from "./logs-tab";
import { Motion } from "./motion";
import { OverviewTab } from "./overview-tab";
import { Badge, embedLevel, sglangLevel, watchLevel } from "./status";

interface NodeViewProps {
  node: PanelNode;
  status: NodeStatus | undefined;
  tab: TabId;
  setTab: (tab: TabId) => void;
  profiles: string[];
  profile: string;
  setProfile: (profile: string) => void;
}

export default function NodeView(props: NodeViewProps) {
  const { node, status, tab, setTab, profiles, profile, setProfile } = props;
  const client = useQueryClient();
  const [refreshing, setRefreshing] = useState(false);
  const [sglang, sglangText] = sglangLevel(status);
  const [embed, embedText] = embedLevel(status);
  const [watch, watchText] = watchLevel(status);

  async function refresh() {
    setRefreshing(true);
    await refreshPorts(client, [node.port]);
    setRefreshing(false);
  }

  return (
    <section className="grid grid-cols-1 gap-4">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
        <h1 className="font-semibold text-lg">{node.label}</h1>
        <span className="font-mono text-muted">{node.port}</span>
        {status?.hostname && <span className="text-muted">{status.hostname}</span>}
        <Badge level={sglang}>{`SGLang ${sglangText}`}</Badge>
        <Badge level={embed}>{`Embed ${embedText}`}</Badge>
        <Badge level={watch}>{`Watch ${watchText}`}</Badge>
        {typeof status?.latency_ms === "number" && (
          <span className="text-muted tabular-nums">{status.latency_ms} ms</span>
        )}
        <Button className="ml-auto" disabled={refreshing} onClick={() => void refresh()}>
          {refreshing ? "Refreshing" : "Refresh"}
        </Button>
      </div>
      <Motion>
        <Tabs.Root value={tab} onValueChange={(value) => setTab(value as TabId)}>
          <Tabs.List aria-label="Node sections" className="mb-4 flex gap-4 border-b">
            {TABS.map(({ id, label }) => (
              <Tabs.Trigger
                key={id}
                value={id}
                className="relative whitespace-nowrap py-2 text-muted hover:text-ink data-[state=active]:font-medium data-[state=active]:text-ink"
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
            />
          </Tabs.Content>
          <Tabs.Content value="logs">
            <LogsTab port={node.port} profile={profile} />
          </Tabs.Content>
        </Tabs.Root>
      </Motion>
    </section>
  );
}
