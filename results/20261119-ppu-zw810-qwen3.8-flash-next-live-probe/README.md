# Qwen3.8-Flash-Next under real traffic: a 1-minute snapshot

**When:** 19 Nov 2026, 18:52–18:53 (HKT), about 40 minutes after the server came up
**What:** Qwen3.8-Flash-Next, INT8 (W8A8), on 4 Alibaba PPU-ZW810 cards (96 GB each), vLLM, tensor parallel 4
**Traffic:** real work from our own agent jobs, not a synthetic benchmark. This is a 61-second look, not a full benchmark.

## TL;DR

- **~68 requests in flight at once.** Almost nothing queued (0–2 waiting).
- **~500 tokens/s generated, ~6,750 prompt tokens/s read.** About 1 request finished per second.
- **72% of prompt tokens came straight from the prefix cache.** The GPUs only had to process ~1,925 prompt tokens/s.
- **KV cache 33–36% full.** It holds about 2.17 million tokens in total; no request has been kicked out (preempted) yet.
- **The box is barely using its CPU and RAM.** 5.6 of 77 allowed cores, 314 of 750 GB allowed RAM, zero stalls.
- **Each user sees ~7 tokens/s**, even though one user alone gets ~109 tokens/s. Big prompts being processed keep pausing everyone's output.

## Throughput (vLLM counters, 61 s window)

| Metric | Value |
| --- | --- |
| Requests running | 63–73 (avg ~68) |
| Requests waiting | 0–2 |
| Generated tokens | **501 tok/s** |
| Prompt tokens | **6,749 tok/s** |
| … of which served from prefix cache | 4,824 tok/s (71.5%) |
| … of which actually computed | 1,925 tok/s |
| Requests finished | 61 (1.0 per second), 0 errors |
| Images | ~3 per second, 83% served from the image cache |
| Average request | 6,832 prompt tokens in, 498 tokens out |

Since the server started (~40 min): 3,268 requests, 17.1 M prompt tokens, 803 K generated tokens, **0 errors, 0 preemptions**, 2 requests hit their length limit.

## Latency (same window)

| Metric | Mean | Rough p50 / p90 |
| --- | --- | --- |
| Time to first token | 2.8 s | ≤5 s / ≤5 s |
| Gap between tokens | 133 ms | ≤75 ms / ≤500 ms |
| Time per output token, per request | 143 ms (~7 tok/s) | ≤150 ms / ≤200 ms |
| Prefill time | 2.0 s | ≤2 s / ≤5 s |
| Queue time | 0.09 s | ≤0.3 s / ≤0.3 s |
| Whole request | 85 s | ≤50 s / ≤240 s |

Percentiles are histogram buckets, so they're upper bounds, not exact values.

**Why each user only gets ~7 tok/s:** vLLM mixes prompt processing into the same steps as generation. Some steps carry up to 16 K prompt tokens. While a big prompt is being processed, everyone else's next token waits, which is why the p90 gap is ≤500 ms instead of ~10 ms.

## The PPU cards (ppu-smi every 5 s, plus one nvtop frame)

| Card | Busy % (avg of 12 samples) | Memory used | Power avg / max | Temp |
| --- | --- | --- | --- | --- |
| 0 | 28% | 89.3 / 96 GiB | 174 / 203 W | 30–40 °C |
| 1 | 90% | 89.3 / 96 GiB | 189 / 217 W | 30–40 °C |
| 2 | 78% | 89.3 / 96 GiB | 176 / 203 W | 30–40 °C |
| 3 | 90% | 89.3 / 96 GiB | 188 / 215 W | 30–40 °C |

- Power cap is 400 W per card, so the cards run at less than half power.
- Clocks: 1,500 MHz core, 1,800 MHz memory. Nothing throttled.
- Memory looks "full" on purpose: vLLM grabs 90% up front. **56 GiB per card is the model; the rest is KV cache.**
- "Busy %" means something was running on the card, not how hard it was working. Each card was sampled 12 times at single instants, so it's noisy. Card 0 was lower in both ppu-smi and nvtop; we don't know why yet.

## CPU, RAM, disk (from the container's cgroup, not `top`)

This runs in a Kubernetes container on a shared host. **`top` and `/proc` show the whole host** (192 cores, 2 TB RAM, load average ~20), not us. The cgroup numbers are ours:

| Resource | Our limit | Used | Notes |
| --- | --- | --- | --- |
| CPU | 77 cores (quota) | **5.6 cores (7.3%)** | 0 throttled periods |
| RAM | 750 GB | **314 GB (42%)** | 245 GB is the model's RAM copy, 68 GB is the vLLM processes |
| Stalls (PSI) | n/a | **0.00%** | CPU, memory and IO pressure all zero |
| Disk | n/a | ~0 | about 0.3 MB written in the minute |

Per process: the 4 GPU workers use ~1 core each, the engine core ~0.7–1, the API server ~0.25.

## Network (container's eth0, 61 s average)

| Direction | Rate |
| --- | --- |
| In (prompts and images arriving) | **0.37 MB/s** |
| Out (streamed answers) | **0.025 MB/s** |
| Loopback (SSH tunnel ↔ vLLM, each way) | 0.66 MB/s |

All traffic arrives over an SSH tunnel. We only measured what was used, not the link's maximum.

## How close to the hardware limits?

> **Update 20 Nov:** we have since measured the cards ourselves ([ppu-bench-20261119-235857](../20261119-ppu-zw810-qwen3.8-flash-next-bench/README.md)). The spec-sheet figures below were too low for compute (407 BF16 TFLOP/s and ~668 INT8 TOPS measured) and too high for usable bandwidth (~2.0–2.09 TB/s measured). With measured numbers the shares are ~9% (1 user), ~36% (256 users) and ~1.1% (live compute).

Inputs (estimates, please read the caveats below):

- **Memory bandwidth:** 2,765 GB/s per card, from Alibaba's PPU spec page (the 810E model; we haven't found a ZW810-specific figure). 4 cards = 11,060 GB/s.
- **INT8 compute:** 246 TOPS per card, from a rehosted Alibaba PPU slide deck (not an official page). 4 cards = 984 TOPS.
- **Model, per generated token:** about 6 B active parameters (10 of 512 experts + 1 shared expert per layer, attention and output layer). That's **~6.5 GB read** (INT8 weights, output layer assumed BF16) and **~12 GFLOP** (2 × 6 B).

| Scenario | What limits it | Theoretical ceiling | We measured | % of ceiling |
| --- | --- | --- | --- | --- |
| **1 user** | memory bandwidth (11,060 GB/s ÷ 6.5 GB) | ~1,700 tok/s | 109 tok/s (17 Nov benchmark) | **~6%** |
| **256 users** | memory, *not* compute (see below) | ~22,600 tok/s | 5,839 tok/s (17 Nov benchmark peak) | **~26%** |
| **Huge batch** | compute (984 TOPS ÷ 12 GFLOP) | ~82,000 tok/s | n/a | n/a |
| **Right now** | compute actually used | 984 TOPS | ~29 TOPS ((1,925 + 501) tok/s × 12 GFLOP) | **~3%** |

**The surprise: at 256 users it's still memory-bound, not compute-bound.** With 256 users each picking 10 of 512 experts, almost every expert (~99%) gets used in every step, so each step reads nearly the whole 125 GB model. That's ~11 ms per step just for reading weights. Compute only becomes the limit at roughly **900+ users at once**.

**Why single-user speed is only ~6%:** each token passes through 48 layers on 4 cards that have to sync after every layer, plus many small kernel launches. At batch 1 that overhead dominates, not the memory reads.

**Caveats:**

- **We have never benchmarked the PPU's memory or compute ourselves.** Our measured 1.15–1.20 TB/s and ~250 TFLOP/s numbers are from a different card (MetaX C550). The cards were busy with real traffic, so we didn't run a microbenchmark now.
- The 246 INT8 TOPS figure is from a third-party copy of Alibaba's slides.
- Bytes and FLOPs per token are estimated from the model config. They exclude attention over the context, the n-gram embedding lookups and routing.
- vLLM's built-in FLOPs and bytes counters exist in this build but read 0 (that feature is off).

## KV cache: how many tokens fit before it "thrashes"

- **Capacity: 2,171,832 tokens** across all requests (vLLM's own number, after the 56 GiB/card of weights).
- At the 262,144-token max context, that's **8.3 full-length requests** at once.
- Right now: 33–36% used, so ~0.7–0.8 M tokens for ~68 requests (~11 K each).
- Only 12 of the 48 layers use normal attention and need per-token KV. The other 36 are linear-attention layers with a fixed-size state per request, which is why so many tokens fit.

**What happens when it fills up:** vLLM doesn't swap to RAM. It **preempts** the newest request, throws its KV away and recomputes it later. That's the "thrashing" point. First, though, it silently drops old prefix-cache blocks no one is using, so the cache hit rate falls before any preemption happens. **Preemptions so far: 0.**

## How this was measured

- Tool: [`lib/live_probe.sh`](../../lib/live_probe.sh) (SHA-256 `2c6b128d58234c6040f76402012442d46cdcac6b781bc998f34a7de67b00fd27` as run; the repo copy differs only by a comment and the nvtop stdin fix). Run as `live_probe.sh /root/qwen38/results/probe-20261119-185153 60 5`.
- Two scrapes of vLLM `/metrics` 61.3 s apart (rates are the counter differences), 12 samples of running/waiting/KV and `ppu-smi` 5 s apart, cgroup `cpu.stat`, `memory.*`, `io.stat` and pressure files, `/proc/net/dev`, then `top -b`, `ps`, `vmstat 1 5` and one nvtop frame. htop and btop are interactive only, so we used `top -b` and `vmstat` for the same data.
- Hardware limits: [Alibaba PPU spec page](https://help.aliyun.com/en/document_detail/2864586.html) for bandwidth; the INT8 figure source is noted in `.planning/workspace/findings.md`.
- Raw files are in `raw/` (git-ignored); their hashes are in `../../raw-files.sha256`.
- Server: `serve.sh` unchanged from the [project README](../../docs/models/qwen3.8-flash-next.md), `--max-num-seqs 256`, prefix caching on.
