# GLM-5.3-Flash W8A8 full benchmark with the pinned CUDA graph capture list, 22 November 2026

First full benchmark of the configuration the [batch-1 diagnosis](../20261122-c550-glm-5.3-flash-vllm-batch1-diagnosis/README.md)
recommended and `projects/deepseek/server/models/glm-5.3-flash-w8a8.env` now sets by default:
`cudagraph_mode` `FULL_AND_PIECEWISE` with `cudagraph_capture_sizes` pinned to
`[1,2,4,8,16,32,64,128,256,384]`, instead of the 51 sizes vLLM generates on its own: `[1,2,4]`, every
8 up to 248, then every 16 up to 512. That ceiling is a fixed default, not `MAX_NUM_SEQS`, so the top 8
sizes exceed the concurrency limit and never serve a decode batch.

Instance `inference-next-metax8--d0c50449cef2-bgi4alqo76`, SSH port 32453. 8 MetaX C550 (64 GiB each),
MACA 3.8.2.6, KMD 3.8.30. vLLM 0.30.0.dev0 (Foretoken-patched) + vLLM-MetaX 0.29.0.dev0,
torch 2.10.0+metax3.8.2.2. RAM copy `model-ram-glm-5.3-flash-w8a8-20261122-060422`, keeper PID 63391.
`MACA_DIRECT_DISPATCH` and `MACA_GRAPH_LAUNCH_MODE` unset.

## Server

```
vllm serve model-ram-glm-5.3-flash-w8a8-20261122-060422 --served-model-name glm-5.3-flash-w8a8
  --tensor-parallel-size 8 --distributed-executor-backend mp --gpu-memory-utilization 0.85
  --max-num-seqs 384 --max-num-batched-tokens 4096 --max-model-len 131072
  --quantization compressed-tensors --dtype bfloat16
  --model-loader-extra-config '{"enable_weights_track": true}' --reasoning-parser glm47
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[1,2,4,8,16,32,64,128,256,384]}'
```

Full command line in [driver/cmdline.txt](driver/cmdline.txt); server log in
[logs/vllm-20261122-152057.log](logs/vllm-20261122-152057.log).

| | 14 Nov, derived 51 sizes | 22 Nov, pinned 10 sizes |
| --- | ---: | ---: |
| Graphs captured | 43 full + 51 piecewise | 2 full + 10 piecewise |
| Graph memory per worker | 1.18 GiB | 0.57 GiB |
| Graph capture time | 94–95 s | 9 s |
| GPU KV cache | 884,429 tokens, 6.75x | 948,128 tokens, 7.23x |

This run's log captured 10 piecewise graphs and 2 full ones; the diagnosis run of the same capture list
recorded 10 full. Both reach the same batch-1 decode cost, and nothing here depends on which it is.

Launch 15:20:57, `init engine (profile, create kv cache, warmup model)` 40.76 s, HTTP ready 15:23:21.
The V2 model runner is in use (`gpu_worker.py:445 Using V2 Model Runner`, log line 397) and async
scheduling is auto-enabled, as `vllm/config/vllm.py:1456-1505` does when `--async-scheduling` is unset
and no disabling condition logs a warning. Neither was changed for this run.

## Short-prompt sweep

![Concurrency](concurrency.png) ([SVG](concurrency.svg), [table](tables-sweep.md))

512-token cap, reasoning effort low, one request per client, 10 waves from 1 to 384 clients.
Zero preemptions throughout.

| Clients | Output tok/s | Per-request tok/s | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 36 | 36.5 | 0.11 | 0.11 | 27.4 |
| 2 | 71 | 35.8 | 0.21 | 0.21 | 27.9 |
| 4 | 128 | 32.4 | 0.20 | 0.20 | 30.8 |
| 8 | 237 | 30.0 | 0.24 | 0.27 | 33.4 |
| 16 | 369 | 24.9 | 1.63 | 1.66 | 40.2 |
| 32 | 623 | 19.9 | 0.57 | 0.60 | 50.2 |
| 64 | 953 | 15.3 | 0.79 | 0.84 | 65.6 |
| 128 | 1,360 | 11.0 | 1.51 | 1.59 | 91.1 |
| **256** | **1,791** | 7.2 | 2.11 | 2.70 | 138.6 |
| 384 | 1,454 | 5.9 | 2.59 | 88.77 | 168.1 |

Aggregate throughput peaks at 256 clients and drops 19% at 384, where TTFT p95 also jumps to 88.8 s
against a p50 of 2.59 s: past 256 the server queues a long tail rather than serving it. 256 is the
operating point, and `MAX_NUM_SEQS` is set to 256 in the profile on this basis. The profile's capture
list now ends at 256 to match; this run was measured with `MAX_NUM_SEQS=384` and a top entry of 384, so
the shipped combination has not itself been launched.

The 16-client TTFT p50 of 1.63 s sits above both its neighbours (8 clients 0.24 s, 32 clients 0.57 s).
That wave ran immediately after the 8-client wave and the server log records Triton JIT compilation
during inference, which vLLM itself flags as a latency spike.

### Against the pre-fix sweep

Same `MAX_NUM_SEQS=384` and 131,072 context, measured on 14 November with vLLM deriving the capture list
([profile sweep](../20261114-c550-glm-5.3-flash-vllm-profile-sweep/README.md), config A). The capture list is the
only launch flag that differs between the two.

| Clients | 14 Nov tok/s | 22 Nov tok/s | Change |
| ---: | ---: | ---: | ---: |
| 1 | 12 | 36 | 3.0x |
| 8 | 78 | 237 | 3.0x |
| 32 | 302 | 623 | 2.1x |
| 128 | 735 | 1,360 | 1.9x |
| 256 | 726 | 1,791 | 2.5x |
| 384 | 909 | 1,454 | 1.6x |

Batch-1 TPOT p50 falls from 84.6 ms to 27.4 ms. The gain is largest where the per-step graph cost
dominates and smallest where compute does.

## Long-context matrix

![Context](context.png) ([SVG](context.svg), [table](tables-matrix.md))

4 prompts per cell, 256-token cap, 1/2/4 concurrent clients at 4K, 16K, 64K and 120K prompt tokens.
Every cell answered all retrieval questions correctly (4/4) and preempted nothing.

Single-stream decode holds at 26.1–26.6 ms per token across all four context lengths, so context length
alone does not slow decode. Concurrency does, and increasingly with context: at 120K, per-request decode
falls from 38.4 tok/s at 1 client to 1.3 at 2 and 1.0 at 4, and TTFT p50 runs 33.3 s, 42.5 s and 86.3 s.
With 4,096 batched tokens, a 120K prompt takes 30 chunked prefill steps, and concurrent prefills and
decodes compete for the same budget.

## Reproducing

On the server, in `/root/deepseek-w8a8`, with the profile started by `MODEL=glm-5.3-flash-w8a8 ./dsctl.sh start`:

```bash
MODEL=glm-5.3-flash-w8a8 ./dsctl.sh test
bash bench/tput/sweep.sh glm53-fix-20261122 1 2 4 8 16 32 64 128 256 384
bash bench/glm-bench.sh
```

`/metrics` was captured before the sweep, between the two stages and after the matrix. The driver script
is [driver/driver.sh](driver/driver.sh), its log [driver/driver.log](driver/driver.log).

Tool SHA-256:

| Tool | SHA-256 |
| --- | --- |
| `bench/tput/sweep.sh` | `1bcda6bc6567c0ed29c06548db9ca86dac6b956ea81d5b8f49bdd6401ca0e107` |
| `bench/glm-bench.sh` | `1ad5e7eba1c44c6302a06b7f52f99596ac583dc847b11e5b2b5b163e46d2eb6f` |
| `lib/serving_sweep.py` | `a0bc5c7e058d96d45b8119021146c9a12e6b46a2953343bea08df991f1456e4d` |
| `lib/prepare_context_cases.py` | `a3fd6a38657c92186a761abeaaa4382f8b43abaedd9324b48c7ba53d2b0de441` |
| `lib/plot_bench.py` | `c029e9e2985c7707459510a902702b1a1934889c16fb9fe517f533d8bb679b67` |

Charts were made on the PC, one invocation per chart so each comes from a single source:

```
plot_bench.py sweep  --output . --utc-offset-hours 8 --short-max-output 512   --environment "..."
plot_bench.py matrix --output . --utc-offset-hours 8 --context-max-output 256 --environment "..."
```

with `--environment` set to these three lines:

```
GLM-5.3-Flash, W8A8 INT8 · 8× MetaX C550 64 GB, tensor parallel 8
vLLM 0.30 (Foretoken) · BF16 KV cache · reasoning effort low
Warm server · 10 pinned CUDA graph sizes
```

[story/](story/) holds the same two charts at 1440 x 2560 for a phone, from the same commands with
`--layout story`. The settings a reader cannot infer from those lines, and the ones this run turned on,
are above and in the server command; the chart header carries only what the numbers mean. All four are
set in Source Sans 3, which `plot_bench.py` loads by default from the git-ignored
`.cache/fonts/`; without those files it falls back to the first installed face in `FONTS`, which on
this PC is Segoe UI. `glm-bench.sh` also runs its own short stage, kept in [matrix/short](matrix/short); it measures
1, 2 and 4 clients with 8 requests each and agrees with the sweep within 8%.

## Layout

- `sweep/short/` — per-concurrency summaries, per-request records and `/metrics` pairs for the 10 waves.
- `sweep/status/` — `serving_sweep.py` status and telemetry per wave, and the `sweep.sh` console logs.
- `matrix/` — the context matrix, one folder per prompt length and concurrency, plus `ctx/` prompts.
- `driver/` — driver script, stage logs and the three `/metrics` snapshots.
- `logs/` — the server log for the whole run.

Raw record hashes are in `raw-files.sha256`.
