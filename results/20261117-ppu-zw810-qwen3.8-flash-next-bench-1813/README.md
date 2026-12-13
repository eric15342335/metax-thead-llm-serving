# Qwen3.8-Flash-Next benchmark, 17 November 2026 (partial)

**Partial run.** Stopped at the user's request at 18:22 (UTC+8), about 9 minutes into the run.
- Completed: the whole short-prompt sweep and 13 of 15 long-context cases.
- Not run: 250K-token prompts with 2 and 4 clients. The interrupted 2-client case had left only a
  before-snapshot and an empty request log; both were deleted.
- Those two cases ran later in [bench-20261117-231057](../20261117-ppu-zw810-qwen3.8-flash-next-bench-2310/README.md). The sweep above 256 clients ran in [bench-20261117-232607](../20261117-ppu-zw810-qwen3.8-flash-next-bench-2326/README.md).

## Setup

| | |
| --- | --- |
| Server | 4 × PPU-ZW810 (96 GiB), SSH port 31558 instance |
| Runtime | vllm-sail 0.31.1.dev0+gdb9527a46.d20261022, `/opt/qwen38-vllm-20261022` |
| Launch | [../../server/serve.sh](../../serve/ppu-zw810/qwen3.8-flash-next/serve.sh) on RAM copy `model-ram-<colleague>-20261117-170105`. Settings: TP4, `--max-num-seqs 256`, `--gpu-memory-utilization 0.90`, prefix caching on, graph mode, `--mm-encoder-attn-backend TRITON_ATTN`, thinking off by default |
| Model | <colleague> W8A8 export: INT8 per-channel weights, INT8 per-token dynamic activations, BF16 vision tower and gates. The KV cache is BF16, 2,138,302 tokens |
| Client | `lib/bench_matrix.py` on the server over loopback. Arguments and tool SHA-256 are in [manifest.json](manifest.json) |
| Tools | `bench_matrix.py` d6c76d5e…, `serving_sweep.py` 34958326…, `prepare_context_cases.py` 39946c10… |
| Mode | Non-thinking. The sweep's `thinking`/`reasoning_effort` kwargs do not apply to Qwen's template |

Short prompts are about 40 input tokens with up to 512 output tokens, in 2 waves (at least 16 requests per level).

Long prompts come from RFC 9293 text with a retrieval question. Each case is 4 requests with output capped at 256 tokens.

Prefix-cache hits during long-context cases were 2.5% of prompt tokens (25K of 997K at 250K) and zero elsewhere, so the prefill numbers are real computation.

## Short prompts

![Concurrency sweep](concurrency.png)

| Clients | Output tok/s | Req/s | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | Per-stream tok/s | Latency p50 (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 109 | 0.21 | 0.07 | 0.53 | 8.8 | 113 | 4.6 |
| 2 | 155 | 0.30 | 0.09 | 1.20 | 11.6 | 86 | 6.0 |
| 4 | 295 | 0.59 | 0.09 | 0.80 | 12.9 | 78 | 6.7 |
| 8 | 536 | 1.05 | 0.18 | 0.26 | 14.5 | 69 | 7.6 |
| 16 | 830 | 1.64 | 0.26 | 2.04 | 17.0 | 59 | 9.5 |
| 32 | 1,403 | 2.77 | 0.46 | 0.54 | 21.8 | 46 | 11.5 |
| 64 | 2,308 | 4.53 | 0.49 | 0.71 | 26.6 | 38 | 14.0 |
| 128 | 3,921 | 7.74 | 0.62 | 1.29 | 31.0 | 32 | 16.4 |
| 256 | 5,367 | 10.59 | 0.76 | 2.81 | 44.5 | 22 | 23.7 |

There were no preemptions. Throughput was still rising at 256 clients, where `--max-num-seqs 256` stops it, so the ceiling is untested.

## Long prompts

![Long context](context.png)

| Prompt tokens | Clients | Prefill (input tok/s) | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | Retrieval correct |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,047 | 1 | 3,907 | 0.41 | 0.51 | 12.8 | 4/4 |
| 4,047 | 2 | 4,923 | 0.60 | 0.80 | 22.4 | 4/4 |
| 4,047 | 4 | 5,056 | 2.22 | 2.27 | 20.9 | 4/4 |
| 16,104 | 1 | 10,524 | 0.91 | 0.92 | 12.0 | 4/4 |
| 16,104 | 2 | 11,016 | 1.55 | 1.97 | 26.4 | 4/4 |
| 16,104 | 4 | 14,519 | 2.65 | 3.36 | 34.3 | 4/4 |
| 63,918 | 1 | 14,812 | 3.76 | 3.76 | 12.0 | 4/4 |
| 63,918 | 2 | 16,086 | 5.58 | 7.19 | 50.6 | 4/4 |
| 63,918 | 4 | 17,836 | 9.14 | 13.06 | 110.2 | 4/4 |
| 131,020 | 1 | 16,248 | 7.59 | 7.64 | 10.0 | 4/4 |
| 131,020 | 2 | 16,885 | 11.38 | 14.91 | 88.7 | 4/4 |
| 131,020 | 4 | 17,644 | 18.67 | 27.91 | 235.1 | 4/4 |
| 249,361 | 1 | 14,409 | 16.86 | 16.88 | 9.2 | 4/4 |

Retrieval was 52 of 52 correct across all completed cases.

Prefill tops out at about 16–18K tokens/s.

A single stream decodes at 9–13 ms per token at every prompt length, including 250K (108 tok/s). The linear-attention layers keep decode cost flat with context.

With 2 or 4 clients, the TPOT p50 rises because the other requests' prefill stalls decoding (the scheduler does not separate them). It is not a property of decode itself.

## Devices (`ppu-smi`, 57 samples every ~10 s across the whole run)

| PPU | Memory used, min–max (MiB of 98,304) | Mean | PPU util | Memory util | Power mean / max (W) | Temp max (°C) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 88,000–89,434 | 88,777 | 93% | 90% | 239 / 313 | 45 |
| 1 | 88,008–89,442 | 88,784 | 93% | 90% | 236 / 309 | 39 |
| 2 | 88,008–89,450 | 88,787 | 90% | 90% | 238 / 309 | 43 |
| 3 | 88,008–89,450 | 88,788 | 91% | 90% | 239 / 311 | 46 |

Memory is about 90% from start to finish, because vLLM preallocates weights (56 GiB) and the KV cache at `--gpu-memory-utilization 0.90`. Load moves it by only about 1.4 GiB, so VRAM shows how much was reserved, not how full the KV cache is.

The cache was never the limit: 250K × 4 is 1M tokens against a 2.1M-token cache, and there were no preemptions.

Utilization (90–93% average) and power show the load. Temperatures stayed at 46 °C or below.

## Equivalent cost at Alibaba Cloud list price

Prices are for qwen3.8-flash on Model Studio (百炼), Beijing region, pay-as-you-go:
- input ¥0.8 per million tokens;
- output ¥2.7 per million tokens.

Sources: [model pricing](https://help.aliyun.com/zh/model-studio/model-pricing) and [qwen3.8-flash](https://help.aliyun.com/zh/model-studio/qwen3-8-flash), read 17 November 2026.

| Workload | Input tok/s | Output tok/s | ¥ per hour | ¥ per minute |
| --- | ---: | ---: | ---: | ---: |
| Short prompts, 1 client | 8 | 109 | 1.1 | 0.02 |
| Short prompts, 128 clients | 325 | 3,921 | 39.0 | 0.65 |
| Short prompts, 256 clients | 446 | 5,367 | 53.5 | 0.89 |
| 64K prompts, 4 clients | 17,836 | 13 | 51.5 | 0.86 |
| 131K prompts, 4 clients | 17,644 | 6 | 50.9 | 0.85 |
| 250K prompt, 1 client | 14,409 | 3 | 41.5 | 0.69 |

These figures use the real-time list price. Batch calls are half price, and cached input costs ¥0.1 per million.

## Files

- `tables.md`, `concurrency.png/.svg` and `context.png/.svg` come from `lib/plot_bench.py results/bench-20261117-181304 --utc-offset-hours 8`.
- `short/` and `ctx-*/` hold one summary per case (tracked) plus requests and Prometheus snapshots. The raw files are git-ignored, and their SHA-256 hashes are in `../../raw-files.sha256`.
- `telemetry.log` is also listed there.
- The run log [../bench-20261117-181304.log](run.log) is tracked. Its last line records the interruption.
