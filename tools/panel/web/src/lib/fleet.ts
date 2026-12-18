import { type QueryClient, useQuery, useQueryClient } from "@tanstack/react-query";
import { useCallback } from "react";
import { toast } from "sonner";
import { api, errorText, type NodeStatus, type PanelConfig, type PanelNode } from "./api";

export type Statuses = Record<number, NodeStatus>;

async function fetchStatuses(ports: number[]): Promise<Statuses> {
  const data = await api<{ nodes?: NodeStatus[] }>(
    `/api/status?ports=${encodeURIComponent(ports.join(","))}`,
  );
  return Object.fromEntries((data.nodes ?? []).map((status) => [status.port, status]));
}

/** Polls only these nodes and merges the result into the fleet's statuses. */
export async function refreshPorts(client: QueryClient, ports: number[]) {
  try {
    const fresh = await fetchStatuses(ports);
    client.setQueryData<Statuses>(["status"], (old) => ({ ...old, ...fresh }));
  } catch (err) {
    toast.error(`Refresh failed: ${errorText(err)}`);
  }
}

/** Polls every registered node; `refreshMs` repeats it, false polls on demand only. */
export function useFleet(refreshMs: number | false) {
  const client = useQueryClient();
  const config = useQuery({
    queryKey: ["config"],
    queryFn: () => api<PanelConfig>("/api/config"),
  });
  const nodesQuery = useQuery({
    queryKey: ["nodes"],
    queryFn: async () => (await api<{ nodes?: PanelNode[] }>("/api/nodes")).nodes ?? [],
  });
  const nodes = nodesQuery.data ?? [];
  const status = useQuery({
    queryKey: ["status"],
    queryFn: () => fetchStatuses(nodes.map((node) => node.port)),
    enabled: nodes.length > 0 && config.data?.server_configured === true,
    refetchInterval: refreshMs,
  });

  const addNode = useCallback(
    async (port: number, label: string) => {
      const data = await api<{ nodes?: PanelNode[] }>("/api/nodes", {
        method: "POST",
        body: { port, label },
      });
      client.setQueryData(["nodes"], data.nodes ?? []);
      void refreshPorts(client, [port]);
    },
    [client],
  );

  const removeNode = useCallback(
    async (port: number) => {
      const data = await api<{ nodes?: PanelNode[] }>(`/api/nodes/${port}`, { method: "DELETE" });
      client.setQueryData(["nodes"], data.nodes ?? []);
    },
    [client],
  );

  let problem = "";
  const failed = config.error ?? nodesQuery.error;
  if (failed) problem = `The panel server did not answer: ${failed.message}`;
  else if (config.data && !config.data.server_configured)
    problem =
      "SERVER is not set in server.env. Copy server.env.example to server.env and fill it in.";
  else if (status.error) problem = `Refresh failed: ${status.error.message}`;

  return {
    config: config.data,
    nodes,
    nodesLoading: nodesQuery.isPending,
    statuses: status.data ?? {},
    refreshing: status.isFetching,
    updatedAt: status.dataUpdatedAt,
    refreshAll: () => void status.refetch(),
    problem,
    addNode,
    removeNode,
  };
}
