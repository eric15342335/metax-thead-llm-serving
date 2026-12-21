export interface PanelConfig {
  profiles: string[];
  default_model: string;
  server_configured: boolean;
}

export interface PanelNode {
  port: number;
  label: string;
}

export interface RamKeeper {
  name: string;
  pid: number;
  path?: string | null;
  size_bytes?: number | null;
}

export interface RamKeeperStopResult {
  ok: boolean;
  port: number;
  pid: number;
  name: string;
  path: string;
  stopped: boolean;
}

export interface NodeStatus {
  port: number;
  reachable: boolean;
  error?: string | null;
  hostname?: string | null;
  latency_ms?: number | null;
  collected_utc?: string | null;
  eth0_ip?: string | null;
  pd_role?: "prefill" | "decode" | "aggregated" | null;
  pd_router?: {
    running: boolean;
    pid: number | null;
    healthy: boolean;
    decode_urls: string[];
    decode_policy: string | null;
    smg_staged: boolean;
  } | null;
  sglang?: {
    up: boolean;
    model: string | null;
    /** dsctl profile from the live launch record/PID; null for hand-started servers. */
    profile?: string | null;
    running_reqs: number | null;
    queue_reqs: number | null;
  } | null;
  embed?: { up: boolean } | null;
  watch?: { running: boolean; pid: number | null; stopped?: boolean } | null;
  hbm?: {
    used_gib_avg: number | null;
    total_gib_avg: number | null;
    pct: number | null;
    gpus: number;
  } | null;
  ram?: { free_gib: number | null; current_gib: number | null; max_gib: number | null } | null;
  governor?: string | null;
  ram_keepers?: RamKeeper[] | null;
}

export interface Job {
  job_id: string;
  action: string;
  port: number | null;
  ports?: number[] | null;
  display_command: string;
  status: string;
  exit_code: number | null;
}

export interface LogTail {
  log?: string | null;
  size_bytes?: number | null;
  mtime_utc?: string | null;
  lines?: string[] | null;
  error?: string | null;
}

export interface ActionPayload {
  action: string;
  port?: number;
  ports?: number[];
  profile?: string;
  no_embed?: boolean;
}

export async function api<T>(url: string, init?: { method: string; body?: unknown }): Promise<T> {
  const res = await fetch(url, {
    method: init?.method,
    headers: init?.body ? { "Content-Type": "application/json" } : undefined,
    body: init?.body ? JSON.stringify(init.body) : undefined,
  });
  const data = await res.json().catch(() => null);
  if (!res.ok) throw new Error(data?.error || `HTTP ${res.status}`);
  if (data === null) throw new Error(`${url} did not return JSON`);
  return data;
}

/** Stops one ram_stage.py keeper by PID, leaving the node's other keepers alone. */
export function stopRamKeeper(port: number, pid: number) {
  return api<RamKeeperStopResult>(`/api/nodes/${port}/ram-keepers/stop`, {
    method: "POST",
    body: { pid },
  });
}

export function errorText(err: unknown) {
  return err instanceof Error ? err.message : String(err);
}
