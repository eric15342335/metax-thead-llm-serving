# GLM-5.3-Flash HiCache Ratio Ladder (2026-12-02)

## The question

We run GLM-5.3-Flash, a large language model whose weights are quantized to 8-bit integers (W8A8 INT8), on two 8-GPU MetaX C550 servers using SGLang (the inference server). Each GPU has 64 GiB (65,536 MiB, or 68.72 decimal GB) of device memory. Under tensor parallelism across all 8 GPUs, each GPU worker process is called a **rank** (ranks `TP0` through `TP7`).

To reuse work across long prompts, SGLang stores the attention state for processed **tokens** (word-piece units of text) in a **KV cache** on the GPUs. **HiCache** adds a second cache level in CPU RAM, called the **host tier**, below the GPU KV cache. Its size is controlled by `--hicache-ratio N`: the host tier holds `N` times as many tokens as the GPU KV cache. The host tier uses **pinned memory** (page-locked CPU RAM that the GPUs can copy to and from directly over DMA without the operating system paging it out). Each GPU rank allocates its own pinned buffer.

The experiment also keeps **speculative decoding** enabled: a small draft layer proposes candidate tokens that the main model verifies in parallel.

The question this experiment answered: what is the largest `--hicache-ratio` value that starts reliably and produces correct outputs under 64k-token agentic coding traffic with speculative decoding enabled?

## The answer

Ratio **11** is the largest ratio that started and passed all 8 test cycles (8/8 PASS). Ratio **12** failed at startup when allocating the pinned host buffer, and ratio **16** failed with the same error.

The production server (port `30253`) continues to run ratio **10**, which also passed 8/8 cycles and was left unchanged by this report.

## Ratio ladder results

All token counts and memory figures below are **per GPU rank**. SGLang logs report memory in decimal gigabytes (`GB`, where `1 GiB = 1.0737 GB`). All timestamps in this report are in UTC, matching the server clocks.

| Ratio | Host tokens per rank | Pinned RAM per rank | Startup | 8-cycle result |
| --- | --- | --- | --- | --- |
| 2 | 979,392 | 12.03 GB | ok | PASS 8/8 |
| 8 | 3,917,376 | 48.14 GB | ok | PASS 8/8 |
| 10 | 4,896,704 | 60.17 GB | ok; serving production on `30253` since about 06:35 | PASS 8/8 |
| 11 | 5,386,368 | 66.19 GB | attempt 1 failed (warm-up timeout); attempt 2 ok | PASS 8/8 |
| 12 | 5,876,032 | 72.20 GB | failed: `cudaErrorMemoryAllocation` on the pinned buffer | not run |
| 16 | 7,834,688 | 96.27 GB | failed: `cudaErrorMemoryAllocation` on the pinned buffer (also on a second box, since reset) | not run |
| no host tier (control) | 0 | 0 | ok | PASS 8/8 |

**How the per-ratio figures were derived:** every token count and GB value was read directly from the `Allocating kv hierarchical KV host pool` lines logged by all 8 ranks (`TP0`–`TP7`) at server startup (`packed MTP KV layers: target_layers=11, draft_layers=1, total_layers=12`). Each increment of 1 in `--hicache-ratio` adds about `489,670` host tokens (`5,386,368 / 11 = 489,669.8`) and about `6.017 GB` of pinned RAM per rank (`60.17 / 10 = 6.017 GB`).

**Verified server logs for each run:**
- Control (no host tier): `raw-30253/sglang-logs/sglang-20261201-223250.log` (`enable_hierarchical_cache=False`, startup complete `2026-12-01 22:43:53`).
- Ratio 2: `raw-30253/sglang-logs/sglang-20261201-220057.log` and `sglang-20261201-231922.log` (`979392 tokens, 12.03 GB host memory`).
- Ratio 8: `raw-30253/sglang-logs/sglang-20261202-055207.log` (`3917376 tokens, 48.14 GB host memory`, startup complete `05:54:46`).
- Ratio 10: `raw-30253/sglang-logs/sglang-20261202-063340.log` (`4896704 tokens, 60.17 GB host memory`, startup complete `06:35:43`).
- Ratio 11: `raw-30673/sglang-logs/sglang-20261202-064212.log` (attempt 1) and `raw-30673/sglang-logs/sglang-20261202-071821.log` (attempt 2; `5386368 tokens, 66.19 GB host memory`).
- Ratio 12: `raw-30253/sglang-logs/sglang-20261202-061908.log` (`5876032 tokens, 72.20 GB host memory`, failed with `cudaErrorMemoryAllocation` at `06:20:58`).
- Ratio 16: `raw-30253/sglang-logs/sglang-20261201-235334.log` (`7834688 tokens, 96.27 GB host memory`, failed with `cudaErrorMemoryAllocation` at `00:01:43` on `2026-12-02`).

## Method

Each ratio that started was tested with `replay_test.py cycles` for 8 **cycles** (seeds `1000` through `8000` in steps of `1000`). A **cycle** is one complete four-part sequence designed to exercise eviction from the GPU KV cache and reload from the host tier:

1. **Fresh agent run:** the model solves a coding task by reading a source file and running tests in 3 steps (tool calls followed by a plain final answer).
2. **Cache flood:** 10 prompts of roughly 67,600 tokens each (about 676,000 tokens total, exceeding the 489,664-token GPU KV cache) to force older prefix entries out of GPU memory and into the host tier.
3. **Replay agent run:** the exact same coding prompt is sent again so that cached prefixes are fetched back from the host tier. In `scores.txt`, every ratio with the host tier enabled served `5,696` host tokens on replay for seeds `1000` and `3000`–`8000`, and `2,240` host tokens on replay for seed `2000`.
4. **Planted-fact check:** a 64k-token document containing the sentence `"the vault passphrase is KESTREL-4471-ZULU"` followed by a question asking for the passphrase.

**Failure rules:** a cycle fails if any of the following occur in either the fresh or replay run:
- a tool call names an unknown tool or contains invalid JSON arguments;
- a reply loops (repeats an 8-word phrase 6 or more times);
- a reply is cut off by the output length limit (`finish_reason == "length"`);
- the run does not finish in exactly 3 steps ending with a plain final answer (no trailing tool calls);
- the final answer is missing `"parser_3"`, the whole word `"201"`, or `"len(header)"`;
- the planted-fact answer (after stripping whitespace) is anything other than `KESTREL-4471-ZULU`.

**Scoring:** all saved cycle JSON files were scored locally with [`score_cycles.py`](score_cycles.py), and the full per-seed output is recorded in [`scores.txt`](scores.txt). All five tested configurations (control, ratios 2, 8, 10, and 11) recorded `0` failed cycles of `8` and `8` exact planted-fact matches of `8`.

## Startup details and the timeout issue

Ratio 11 was tested on the second server (port `30673`) and required two startup attempts because of startup timing rather than memory limits:

- **Attempt 1 (`raw-30673/sglang-logs/sglang-20261202-064212.log`):** all 8 ranks allocated the `66.19 GB` host pool at `06:53:32`–`06:53:39`, and SGLang logged `Application startup complete.` at `07:04:48`. SGLang's internal warm-up request then hit its 600-second HTTP read timeout (`read timeout=600`), and `kill_process_tree` shut the server down at `07:14:49`.
- **Attempt 2 (`raw-30673/sglang-logs/sglang-20261202-071821.log`):** started at `07:18:21` and allocated the `66.19 GB` host pool at `07:28:22`–`07:28:26`. The start script's 1200-second health wait (`START_TIMEOUT=1200` in `dsctl.sh`) expired at `07:38:44` (`raw-30673/glm-tests/run_ratio11_retry.out`) and exited while leaving the server running. Fourteen seconds later, at `07:38:58`, SGLang logged `Application startup complete.`. The server logged `The server is fired up and ready to roll!` at `07:41:10`, and `GET /health` returned `200 OK` at `07:41:16`. The 8-cycle test then ran from about `07:41` to `08:03` (`raw-30673/glm-tests/cycles_ratio11b.log` and `sglang-20261202-071821.log`, last request at `08:03:30`).

Both ratio-11 logs contain repeated warnings that Triton kernels were still compiling after serving began (`Serving-time compilation can stall the engine; pre-compile it during engine init.`). That cold kernel compilation accounts for the ~20-minute startup time on `30673`, which exceeds the start script's 1200-second health wait.

## Pinned-limit hypothesis and what is not known

- **Measured boundary:** ratio 11 (`66.19 GB` pinned RAM per rank) started and passed 8/8 cycles, while ratio 12 (`72.20 GB` pinned RAM per rank) failed at startup with `cudaErrorMemoryAllocation`. On this hardware and runtime, the per-rank pinned allocation ceiling lies between `66.19 GB` and `72.20 GB`.
- **Unconfirmed hypothesis:** the pinned host buffer per rank may be capped by the GPU's own memory size, `65,536 MiB = 68.72 GB`. Ratio 11 (`66.19 GB`) sits below `68.72 GB`, whereas ratio 12 (`72.20 GB`) exceeds it. Both observations are consistent with this cap, although no experiment tested the underlying driver or runtime mechanism directly, so this remains a hypothesis.
- **Container RAM is not the bottleneck:** the container's memory ceiling is `1,502.2 GB`, and the second box (`30673`) used about `538 GB` total while running ratio 11.
- **Why ratio 16 is unusable:** ratio 16 requests `96.27 GB` of pinned RAM per rank, which is above ratio 12 (`72.20 GB`), where allocation already fails.

## Raw folders

- `raw-30253/`: records pulled from the production server (`30253`), containing `glm-tests/` (the `replay_test.py` harness, cycle JSON outputs, and `.out`/`.log` transcripts for control and ratios 2, 8, 10, 12, and 16) and `sglang-logs/` (SGLang startup/serving logs, RAM-staging logs, and PID files).
- `raw-30673/`: records pulled from the second server (`30673`), containing `glm-tests/` (ratio 11 cycle JSON, retry outputs, and `ratio11_after_start.sh`), `sglang-logs/` (both ratio 11 server logs, RAM-staging log, and PID files), and `deepseek-w8a8-copy/` (an exact copy of the server scripts, `dsctl.sh`, runtime file, and model profile files that ran).
- `.log` files inside these folders are git-ignored by the repository, which is expected; they remain on disk beside this report.

## Current state of each box

- **Production box (`30253`):** serving GLM-5.3-Flash at `HICACHE_RATIO=10` since about `06:35` UTC on `2026-12-02`. This report makes no changes to that server.
- **Second box (`30673`):** deleted by the user on 2026-12-02, after the 8-cycle test. Its test server and RAM-staged model copy (held by process `12209`, recorded in `raw-30673/sglang-logs/ram-glm-5.3-flash-w8a8-int8-v2-sglang-nodcp-hicache.pid`) were removed with the pod. Everything this report cites from that box was copied to `raw-30673/` before deletion.
