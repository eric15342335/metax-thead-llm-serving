# Qwen3.8-Flash-Next benchmark, 17 November 2026: 256 to 1024 clients

This run tests short prompts above the 256-client cap of the [earlier run](../20261117-ppu-zw810-qwen3.8-flash-next-bench-1813/README.md). It started at 23:26 (UTC+8).

**Server change.** The server was restarted with `serve.sh RAM_DIR --max-num-seqs 1024`, all other flags unchanged, and the smoke test passed (image, text, thinking, tool call).
- The KV cache is now 2,052,191 tokens; it was 2,138,302 with 256.
- Startup took about 3 minutes.
- Log: `/root/qwen38/logs/serve-seqs1024-20261117-232121.log`.

**Benchmark settings.** `bench_matrix.py --short-levels 256,384,512,768,1024`, with the same tools (SHA-256 identical, see [manifest.json](manifest.json)) and the same prompt shape: about 40 input tokens, up to 512 output, 2 waves per level.

## Results

![Concurrency sweep](concurrency.png)

| Clients | Output tok/s | Req/s | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | Per-stream tok/s | Latency p50 (s) | Equivalent ¥/h |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 5,839 | 11.53 | 1.06 | 1.54 | 41.4 | 24 | 21.7 | 58.2 |
| 384 | 5,582 | 10.98 | 0.77 | 4.27 | 64.9 | 15 | 34.1 | 55.6 |
| 512 | 4,892 | 9.65 | 2.45 | 40.83 | 85.3 | 12 | 46.4 | 48.8 |
| 768 | 4,967 | 9.80 | 38.25 | 47.08 | 86.7 | 12 | 63.5 | 49.5 |
| 1024 | 4,765 | 9.42 | 50.02 | 90.57 | 93.7 | 11 | 95.9 | 47.5 |

There were no preemptions. The ¥/h column uses the Alibaba list price from the earlier report: ¥0.8 per million input tokens and ¥2.7 per million output tokens.

**Throughput peaks at 256 clients.** At 256 the server produced 5,839 tok/s, against 5,367 in the earlier run at the same level. Going above 256 makes every request slower and lowers total throughput.

**The server never ran more than 448 requests at once.** In the Prometheus telemetry, `num_requests_running` peaked at 448. At 768 and 1024 clients the rest waited in the queue, which is why TTFT jumps to 38–50 s.

The likely limit is the hybrid cache, not `--max-num-seqs`:
- the attention block size is 784 tokens, set to match the size of the linear-attention state;
- with prefix caching the Mamba cache mode is `align`;
- each request therefore holds several blocks from a shared pool of about 2,600.

This is inferred from the startup log and has not been tested.

**Recommendation:** keep `--max-num-seqs 256` for production, as `server/serve.sh` already sets it. Higher values add latency and give no throughput. Production went back to 256 at 23:43, and the smoke test passed.

## Devices (`ppu-smi`, 58 samples)

| PPU | Memory used (MiB of 98,304) | PPU util | Memory util | Power mean / max (W) | Temp max (°C) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 88,192–88,734 | 98% | 90% | 253 / 295 | 41 |
| 1 | 88,192–88,742 | 77% | 90% | 249 / 293 | 36 |
| 2 | 88,192–88,742 | 92% | 90% | 251 / 296 | 40 |
| 3 | 88,192–88,726 | 98% | 90% | 253 / 294 | 42 |

## Files

- [tables.md](tables.md) and `concurrency.png/.svg` come from `lib/plot_bench.py results/bench-20261117-232607 --output results/bench-20261117-232607 --utc-offset-hours 8`.
- `short/c*-summary.json`, [manifest.json](manifest.json) and the run log [../bench-20261117-232607.log](run.log) are tracked.
- The request records, Prometheus snapshots and `telemetry.log` are git-ignored. Their SHA-256 hashes are in `../../raw-files.sha256`.
