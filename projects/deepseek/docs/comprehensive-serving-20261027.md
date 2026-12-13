# Comprehensive serving experiment — 27–28 October 2026

**Status: stopped 28 October 00:25 HKT after a correctness failure. Partly complete.** Numbers below are final for the stages that ran. Local evidence: [`../results/comprehensive-20261027/`](../../../results/20261027-c550-deepseek-v4-flash-comprehensive/). The running log this report replaces is archived in `artifacts/history/planning-and-stale-docs-2026-10-28.zip`.

## Results in short

1. Best throughput: **674.6 tok/s** total, 32 clients, `max-num-seqs 32`, 64 short requests.
2. One client: about **56.5 tok/s**.
3. One long prompt at a time: correct at 32K, 131K and 262K tokens. At about 1M tokens the answer was empty.
4. **Four copies of one 32K prompt at once: all 6 finished answers wrong.** The same prompt alone was answered correctly. Cause not found. Do not send several long prompts at once until this is diagnosed.
5. Server token counters matched the client token totals in every completed case.

## Setup

- Hardware and software: 8× MetaX C550 64 GiB; MACA 3.8.2.6, PyTorch 2.10 MetaX, MCOP 0.4.13, MetaX vLLM 0.28.
- Topology: the 24 October mx-smi matrix shows MetaXLink connectivity between every GPU pair. This supports the full-mesh description. It does not measure bandwidth or show physical cabling.
- Model: the preview checkpoint `metax-tech/DeepSeek-V4-Flash-FlexSMQ-AWQ-W8A8` (not the 0731 release), loaded from the RAM copy `/root/deepseek-w8a8/model-ram-20261027-2118`.
- Fixed server settings: TP8, compressed-tensors INT8 W8A8, BF16 attention and KV cache, INT8 auxiliary indexer cache, block size 256, `gpu-memory-utilization 0.85`, `FULL_DECODE_ONLY` CUDA graphs, `deepseek_v4` reasoning parser.
- Every request: thinking on with low effort, temperature 1, top_p 1, seed 42, no output-token limit. Requests had to stop on their own; only the server context length limits them.

## What ran

| Stage | Server | Workload | Outcome |
| --- | --- | --- | --- |
| Anchor | 1M context, `max-num-seqs 4`, batch 4096, prefix cache on | 16 short queries at 1, 2, 3, 4, 8 clients | Done |
| More sequences, 16 requests | 1M, `max-num-seqs 32`, batch 4096, prefix cache on | Same 16 queries at 1, 2, 4, 8, 16 clients | Done |
| More sequences, 64 requests | Same server | The 16 queries 4 times, at 8, 16, 32, 64 clients | Done |
| Long context | 1M, `max-num-seqs 4`, batch 4096, prefix cache off | One retrieval prompt each at ~32K, ~131K, ~262K, ~1M tokens | 3 correct, ~1M wrong |
| Prefill budget, batch 4096 | Same server | Eight ~32K prompts at 4 clients | **Stopped**: 6 of 8 finished, all wrong |
| Prefill budget, batch 2048 and 8192 | 1M, `max-num-seqs 4` | Same eight prompts, plus one ~131K prompt | Not run |
| Larger prefill budget | 256K, batch 4096 and 16384 | Same eight prompts, plus one ~131K prompt | Not run |
| Four ~300K prompts at once | — | Queued to start after the suite | Not run |

The 64-request workload repeats the same 16 queries four times. It measures sustained batching and queueing, not 64 different tasks or 4 independent repeats.

## Throughput

Total tok/s = generated tokens (reasoning included, as counted by the server) ÷ wall time of the whole case. "First text" = time until the first non-empty reasoning or answer text. "Gap" = median time between streamed text events; one event is not always exactly one token. Values are rounded; exact values are in each case's `*-summary.json`. Output lengths vary per run, so comparisons between rows are observations, not controlled fixed-length tests.

### Anchor, `max-num-seqs 4`

| Clients | Done | Tokens | Time | tok/s | First text p50 | Gap p50 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 16/16 | 25589 | 451.3 s | 56.7 | 170.4 ms | 17.43 ms |
| 2 | 16/16 | 26465 | 249.2 s | 106.2 | 185.5 ms | 18.27 ms |
| 3 | 16/16 | 28439 | 201.0 s | 141.5 | 201.2 ms | 19.99 ms |
| 4 | 16/16 | 27419 | 159.0 s | 172.5 | 201.5 ms | 20.03 ms |
| 8 (4 active, rest queued) | 16/16 | 26607 | 150.2 s | 177.2 | 27.1 s | 19.86 ms |

- 8 clients only add queueing: first text p95 was 45.86 s, against 0.507 s at 4 clients.
- 3 clients reached 141.5 tok/s, with 10-second windows at 147.5–148.7 tok/s. An earlier run with `max-num-seqs 3` had no matching CUDA graph, fell back to eager decode and gave 20–23 tok/s. That earlier workload was different, so this is a diagnosis, not a measured speed-up.
- The 1-client case briefly overlapped tokenizer preparation on the CPU.

### `max-num-seqs 32`, 16 requests

| Clients | Done | Tokens | Time | tok/s | First text p50 | Gap p50 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 16/16 | 24945 | 441.6 s | 56.5 | 185.6 ms | 17.48 ms |
| 2 | 16/16 | 29280 | 273.9 s | 106.9 | 185.5 ms | 18.36 ms |
| 4 | 16/16 | 27443 | 143.8 s | 190.8 | 191.6 ms | 19.81 ms |
| 8 | 16/16 | 26036 | 93.8 s | 277.6 | 205.5 ms | 22.49 ms |
| 16 | 16/16 | 26579 | 93.5 s | 284.4 | 534.9 ms | 26.86 ms |

- The server captured 7 of 7 `FULL` decode graphs and was healthy at 23:15:39.
- With 32 slots, 8 clients no longer queue: first text 205.5 ms, against 27.1 s with `max-num-seqs 4`.
- 1-client speed is within 0.36 % of the anchor. One run each; not a statistical test.
- 16 requests finish too fast at high concurrency to show sustained throughput. The 64-request table does.

### `max-num-seqs 32`, 64 requests

| Clients | Done | Tokens | Time | tok/s | First text p50 | First text p95 | Gap p50 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 8 | 64/64 | 103038 | 325.0 s | 317.1 | 194.5 ms | 335.5 ms | 22.42 ms |
| 16 | 64/64 | 107272 | 226.6 s | 473.4 | 209.0 ms | 364.9 ms | 27.55 ms |
| 32 | 64/64 | 105053 | 155.7 s | 674.6 | 286.7 ms | 551.6 ms | 34.09 ms |
| 64 (32 active, rest queued) | 64/64 | 109242 | 167.3 s | 652.9 | 3.54 s | 73.78 s | 33.83 ms |

- All 256 responses stopped on their own with a non-empty answer.
- More than 32 clients only queue: total speed drops slightly and p95 first text grows to 74 s.
- Each stream slows as clients are added: median gap 17.5 ms at 1 client, 34 ms at 32 clients.

## Long context

### One request at a time

| Target | Prompt tokens | Result | Output tokens | Time |
| --- | --- | --- | --- | --- |
| ~32K | 32760 | Correct | 123 | 17.3 s |
| ~131K | 131121 | Correct | 154 | 41.6 s |
| ~262K | 262009 | Correct | 561 | 71.1 s |
| ~1M | 998852 | **Wrong**: empty answer; the reasoning drifted to unrelated coin-change code | 2611 | 678.1 s |

Test prompt: [RFC 9293](https://www.rfc-editor.org/rfc/rfc9293.txt) text repeated as filler, with three records inserted near 10 %, 50 % and 90 % of the prompt. Expected answer: `alpha=RIVER-8427`, `beta=CEDAR-5193`, `gamma=ORBIT-2068`. Prompt token counts include 4 chat-template tokens. This is a synthetic retrieval test, not a general long-context quality score.

### Four requests at once

Stage `prefill-b4096-eight`: same server instance as the single requests above, prefix cache off, 4 clients. All eight requests used the exact ~32K prompt that was answered correctly alone (prompt SHA-256 starts `b3f78ffd8d37543e` in every case).

| Request | Prompt tokens | Output tokens | Time | Answer |
| --- | --- | --- | --- | --- |
| 0 | 32760 | 22711 | 505.5 s | Invented JSON list of TCP connections |
| 1 | 32760 | 16704 | 374.5 s | Unrelated Python parsing code |
| 2 | 32760 | 14756 | 330.9 s | Summary of TCP audit-trail events |
| 4 | 32760 | 15176 | 326.6 s | Invented "AUDIT RECORD" section text |
| 5 | 32760 | 3946 | 85.3 s | Called the prompt a joke |
| 6 | 32760 | 15128 | 320.6 s | Made-up record numbers |

- None of the six answers contains any expected value. Alone, the same prompt needed 123 output tokens and 17.3 s.
- Requests 3 and 7 had not finished when the suite was stopped at 00:25 HKT. This case has no end-of-case metrics or summary file.
- The server log `server-prefill-b4096.log` shows no error or traceback.
- Root cause not isolated. Raw answers: `prefill-b4096-eight/c4-requests.jsonl` (same rows: `prefill-eight-first6-20261028.jsonl`).

## Answer quality, short queries

- Anchor: 80 natural completions, 134519 generated tokens, server counters matched in every case, no empty answer. Reasoning was 35–42 % of generated tokens.
- Correct answers checked: purchase arithmetic (134 yuan) and a throughput comparison (40 against 50 tok/s, 25 % more).
- The interval-merging code answer breaks the "do not change the input" rule: `sorted()` copies only the outer list and `last[1] = ...` edits the caller's inner lists. Found by reading the code; it was not run. In the `max-num-seqs 32` 16-request cohort only the 2-client answer had this bug. This does not show that concurrency causes it.
- `max-num-seqs 32`, 16 requests: 80 natural stops, 134283 tokens, counters matched, no empty answer.
- Prefix cache: the anchor counters show 952 prefix-query tokens and zero hits (`anchor/prefix-cache-audit.json`). The ~70 % hit rate logged earlier came from Open WebUI chat history, not from these benchmarks.

## GPU memory per card

| Snapshot | Allocated | Free | Model | KV cache | Graphs | Other |
| --- | --- | --- | --- | --- | --- | --- |
| `max-num-seqs 4`, 1M, warmed, 23:13 | 58.314 GiB (91.1 %) | 5.686 GiB | 35.51 GiB | 14.447 GiB: 9728 blocks, 1,762,970 tokens | ~0.10 GiB | 8.257 GiB |
| `max-num-seqs 32`, 1M, fresh, 23:16 | 57.139 GiB (89.3 %) | 6.861 GiB | 35.51 GiB | 14.475 GiB: 9747 blocks, 1,766,413 tokens | 0.15 GiB | 7.004 GiB |

- `gpu-memory-utilization 0.85` is a profiling budget, not a hard cap. vLLM reported 63.59 GiB usable, a 54.05 GiB target, ~4.09 GiB already in use at startup, and graph memory outside the budget.
- "Other" mixes non-Torch growth, worker allocations and accounting differences. It is not a full allocator breakdown. Peak activations (~1.4 GiB) overlap these figures; do not add them again.
- Startup KV estimates at 1M context, from the source code: 7.72, 9.01, 11.61 and 16.79 GiB per GPU for batch budgets 2048, 4096, 8192 and 16384 (`../results/batch-context-reserve-20261027.json`). This is why batch 16384 was planned at 256K, not 1M.
- Files: `vram-breakdown-2313.json`, `vram-breakdown-2316.json`.

## Host and GPU load

- Anchor averages over active samples at 1, 2, 3, 4, 8 clients: GPU use 21.5, 23.8, 28.1, 26.8, 27.8 %; board power 149.6, 155.7, 166.8, 164.1, 165.8 W per card. Ramp-up and ramp-down are included.
- At 3 clients (23:05:39 snapshot): host CPU 89–90 % idle.
- Host: 224 logical CPUs; container CPU quota 154 cores; memory limit 1,502,164,811,776 bytes (~1399 GiB).
- GPU0 check before the run: HBM 274,434 MB/s, PCIe RX 1,016 MB/s, XCORE clock 1,371 MHz. These are accelerator counters, not network speed.
- Logs: `bandwidth.log`, `vmstat.log`, `mpstat.log`, `anchor/resource-summary.json`, and one `telemetry.log` per stage.

## Evidence and tools

Local storage checked 29 October: **18 completed cases, 420 requests and 696,856 generated tokens**. Raw request counts, client token usage and server counters agree in every completed case. Six more saved responses belong to the interrupted case and are excluded. These checks confirm storage and accounting.

1. Open the [evidence index](../../../results/20261027-c550-deepseek-v4-flash-comprehensive/README.md) to find a workload or log.
2. Use the [case table](../../../results/20261027-c550-deepseek-v4-flash-comprehensive/verified-case-index-20261029.csv) for exact measurements and accounting checks.
3. Use the [SHA-256 inventory](../../../results/20261027-c550-deepseek-v4-flash-comprehensive/evidence-inventory-20261029.csv) to check file integrity.

- Per case, under `../results/comprehensive-20261027/<stage>/`: Prometheus metrics before and after (`*.prom`), every request with full text (`*-requests.jsonl`), `*-summary.json` and `status.json`. Anchor audits: `completion-audit.json`, `content-accounting.json`, `evidence-audit.json`.
- Timeline: `journal.log`. Server logs: `server-*.log`. Launch scripts used: `serve-*.sh`. Client logs: `bench-*.log`.
- The four-300K validation never started: `validation-four-300k-20261028/journal.log` holds only the queue line. Planning inputs: `four-sequence-context-headroom.json`, `context-around-300k.json`.
- Tools, all matching the SHA-256 recorded at run time. On 29 October the collector and context generator became shared tools for every model in `../../../lib/`, so the current files differ; the versions with these hashes are in git commit `162f11d`.
  - Collector: `../benchmarks/serving_sweep.py` (`8e35494970dcca9ab47a2115432b854d5708b58069569cf6c4c26ab924f7d674`).
  - Context generator: `../benchmarks/prepare_context_cases.py` (`ad93bdf63b035b4fe2d5d2d66ca61a670d62aaeca6baf210cb45f2a3c50ab8ad`).
  - Controller: `../benchmarks/run_comprehensive_serving_20261027.sh` (`bbd22d2f10a4e0774b98291cf53c899dcdad11f90b50fe73c79ba8d822c34cf4`).
- The collector passed the local quality gate and its unit tests before the run. The shell controller passed `bash -n`; shellcheck was not installed.
- Remote originals, on the instance disk: `/root/deepseek-w8a8/comprehensive-serving-20261027/`, `/root/deepseek-w8a8/benchmarks-serving-anchor-20261027-2259/`, `/root/deepseek-w8a8/logs/`.
