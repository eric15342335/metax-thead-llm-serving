// Made-up data in the shape of the panel server's answers. Shared by the mock API and the tests.

const GIB = 1024 ** 3;
const WHEN = "2026-01-01T00:00:00Z";

export const config = {
  profiles: ["example-model-a", "example-model-b"],
  default_model: "example-model-a",
  server_configured: true,
};

export const nodes = [
  { port: 20001, label: "node-1" },
  { port: 20002, label: "node-2" },
];

export function nodeStatus(port) {
  const first = port === 20001;
  return {
    port,
    reachable: true,
    error: null,
    hostname: `node-${first ? 1 : 2}.example.invalid`,
    latency_ms: first ? 212 : 248,
    collected_utc: WHEN,
    eth0_ip: first ? "172.20.25.40" : "172.20.14.92",
    pd_role: first ? "prefill" : "decode",
    pd_router: first
      ? {
          running: true,
          pid: 7777,
          healthy: true,
          decode_urls: ["http://172.20.14.92:8000"],
          decode_policy: "round_robin",
          smg_staged: true,
        }
      : null,
    sglang: first
      ? {
          up: true,
          model: "example-model-b",
          // Not the first profile in the list, so the Actions tab must pick it up from here.
          profile: "example-model-b",
          running_reqs: 12,
          queue_reqs: 3,
        }
      : { up: false, model: null, profile: null, running_reqs: null, queue_reqs: null },
    embed: { up: first },
    watch: first
      ? { running: true, pid: 9001, stopped: false }
      : { running: false, pid: null, stopped: true },
    hbm: first
      ? { used_gib_avg: 58.4, total_gib_avg: 64, pct: 91.3, gpus: 8 }
      : { used_gib_avg: 0.6, total_gib_avg: 64, pct: 0.9, gpus: 8 },
    ram: first
      ? { free_gib: 51.2, current_gib: 972.8, max_gib: 1024 }
      : { free_gib: 880, current_gib: 144, max_gib: 1024 },
    governor: first ? "performance" : "powersave",
    ram_keepers: first
      ? [
          {
            name: "example-model-a",
            pid: 4321,
            path: "/root/model-ram-example-model-a-20260101-000000",
            size_bytes: 120 * GIB,
          },
          {
            name: "example-model-b",
            pid: 4322,
            path: "/root/model-ram-example-model-b-20260102-000000",
            size_bytes: 96 * GIB,
          },
        ]
      : [],
  };
}

const SPEC_ROWS = [
  [1, 240, 2.91, 0.637, 61.2, 70.4],
  [2, 180, 2.88, 0.627, 118.9, 131],
  [3, 4, 2.7, 0.6, 160.1, 170.2],
  [4, 210, 2.84, 0.613, 229.5, 251.8],
  [8, 330, 2.79, 0.597, 431.7, 470.3],
  [16, 410, 2.75, 0.583, 802.4, 871.9],
  [32, 280, 2.71, 0.57, 1440.6, 1533.1],
  [64, 150, 2.66, 0.553, 2350.8, 2492.5],
];

/** @returns {import("../src/lib/kv-spec").KvSpecReport} */
export function kvSpec(port) {
  return {
    port,
    host: nodeStatus(port).hostname,
    model: "example-model-a",
    collected_utc: WHEN,
    l1: {
      pools: [{ dtype: "bfloat16", tokens: 1200000, size_gb: 18.25 }],
      max_total_num_tokens: 1200000,
      max_total_num_tokens_swa: 300000,
      used_tokens: 410000,
      memory_gb: 18.25,
      token_usage: 0.34,
    },
    l2: { total_tokens: 4000000, used_tokens: 2600000, host_gb: 60 },
    l3: {
      shared_gib: 420,
      shm_dir: "/dev/shm/example",
      shm_bytes: 310 * GIB,
      config: { max_kv_gb: 400, extra_shared_gb: 20, rank_local_gb: 2, workers: 8 },
    },
    live: { running_reqs: 12, queue_reqs: 3 },
    prefill: {
      cache_hit_rate_gauge: 0.7425,
      cached_tokens: 7400000,
      new_tokens: 2600000,
      batches: 1860,
      effective_tokens: {
        device_hit: 4100000,
        host_hit: 2200000,
        storage_hit: 1100000,
        input: 2600000,
        total: 10000000,
        hit_rate: 0.74,
      },
    },
    spec: {
      num_steps: 3,
      num_draft_tokens: 4,
      verify_calls_total: 182340,
      max_cuda_graph_bs: 32,
      max_running_requests: 384,
      launch_args: { "--max-running-requests": 384 },
      rows: SPEC_ROWS.map(([batch_size, samples, accept_len, accept_rate, mean, peak]) => ({
        batch_size,
        samples,
        accept_len,
        accept_rate,
        mean_throughput: mean,
        peak_throughput: peak,
        in_cuda_graph: batch_size !== 64,
      })),
    },
  };
}

// One of each kind the log viewer sorts lines into, repeated to the requested length.
const LOG_KINDS = [
  (i) =>
    `[2026-01-01 00:00:${pad(i)} TP0] Prefill batch, #new-seq: 2, #new-token: 8192, #cached-token: 24576`,
  (i) =>
    `[2026-01-01 00:00:${pad(i)} TP0] Decode batch, #running-req: 12, #token: 41230, gen throughput (token/s): ${600 + (i % 40)}`,
  (i) =>
    `[2026-01-01 00:00:${pad(i)}] INFO:     127.0.0.1:5${pad(i)} - "GET /v1/loads HTTP/1.1" 200 OK`,
  (i) => `[2026-01-01 00:00:${pad(i)}] HEALTH_CHECK ok`,
  (i) =>
    `[2026-01-01 00:00:${pad(i)}] INFO:     10.0.0.7:4${pad(i)} - "POST /v1/chat/completions HTTP/1.1" 200 OK`,
  (i) =>
    `[2026-01-01 00:00:${pad(i)}] transfer_engine_impl.cpp:512 MLA-DEDUP-TIMING stage=${i % 3} ms=1.${pad(i)}`,
  (i) =>
    `[2026-01-01 00:00:${pad(i)}] ReqTimeStats {"rid": "req-${i}", "queue_ms": 3.1, "prefill_ms": 41.7, "decode_ms": 812.4}`,
  (i) => `[2026-01-01 00:00:${pad(i)}] WARNING scheduler.py: queue is growing (${i % 9} waiting)`,
];
const LOG_TAIL = [
  "[2026-01-01 00:01:00] ERROR KVTransferError: bootstrap room 41 timed out",
  "Traceback (most recent call last):",
  '  File "/sgl/srt/disaggregation/mooncake/conn.py", line 210, in poll',
];

function pad(i) {
  return String(i % 60).padStart(2, "0");
}

export function logTail(port, count) {
  const body = Math.max(0, count - LOG_TAIL.length);
  return {
    port,
    log: "/root/logs/sglang-example.log",
    size_bytes: 482113,
    mtime_utc: WHEN,
    lines: [
      ...Array.from({ length: body }, (_, i) => LOG_KINDS[i % LOG_KINDS.length](i)),
      ...LOG_TAIL,
    ].slice(-count),
  };
}
