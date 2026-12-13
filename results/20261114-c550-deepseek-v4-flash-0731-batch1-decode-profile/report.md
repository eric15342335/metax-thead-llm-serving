# Batch-1 decode profile: DeepSeek V4 Flash 0731 W8A8

14 November 2026. MetaX C550 × 8, TP8, BF16 KV, vLLM 0.28.0 and MetaX plugin 0.28.0. The baseline profile uses `FULL_DECODE_ONLY` graphs and async scheduling. The server was started from the live RAM stage identified in [stage 1](stage1-load.md).

**Incomplete: the normal server was not restored.** The eager profiler's stop request was still processing after more than ten minutes and repeatedly logged shared-memory broadcast queue warnings. Its eight rank trace files were written, but its built-in summaries had not completed. At 01:49:34, `./dsctl.sh stop` was used to restore normal service; the workers exited, but the API process did not exit within the script's 120-second graceful timeout. The subsequent profile-only start did not run because it was chained with `&&`. At the last check, the loopback API refused connections, eager API PID 109140 remained alive waiting for HTTP connections to close, and RAM keeper PID 7788 remained alive. No forced termination or unsupported workaround was attempted. The eager trace files are preserved. Further action requires the user's direction under the workspace rule to stop on substantive failures.

## Baseline and profiler effect

The unchanged `serving_sweep.py` sent eight sequential requests to loopback, each capped at 512 output tokens. All eight reached the cap. The measured output throughput was **62.91 tokens/s**, and estimated median TPOT was **15.556 ms** (p95 15.620 ms). The previous result was 63.2 tokens/s and 15.5 ms. The 4,096 generated tokens include reasoning. The collector estimates TPOT from usage and streamed events; event gaps are not necessarily individual token latencies.

One 512-token graph-mode request under torch profiler measured 17.882 ms estimated TPOT. One unprofiled eager-mode request measured 135.348 ms; its first use emitted a JIT compilation warning. The profiled eager request measured 177.164 ms. These are single requests, not controlled repeat distributions. The graph/eager difference includes changes in execution, synchronization, profiling and possible warmup.

## What the graph trace shows

The profiler captured one prefill and 511 decode iterations on each rank. Device kernel rows are present. Rank 0 records 511 `mcGraphLaunch` calls and 511 decode annotations, consistent with one graph replay per observed decode. The same trace contains 1,026 `mcEventSynchronize` and one `mcDeviceSynchronize` markers across the entire capture. Their placement and critical-path cost have not been established. Profiling began before the request, so totals below can include prefill. Durations on separate streams can overlap and cannot be added into a wall-time budget.

| Quantity | Measured value | Interpretation |
| --- | ---: | --- |
| Normal unprofiled TPOT | 15.556 ms/token | Eight-request median, includes serving and streaming effects |
| Profiled graph TPOT | 17.882 ms/token | One request, profiler perturbs timing |
| Rank 3 self device time | 8.442 s over capture | Includes prefill; sum of device event durations, not a non-overlapping wall-time partition |
| Rank 3 decode all-reduce kernel durations | 1.319 ms/step | 673.890 ms / 511; 87 calls per step; includes peer waiting |
| Host/launch gaps and GPU idle | Not resolved | Requires aligned per-step timeline and interval-union analysis |
| Communication transfer versus rank arrival wait | Not resolved | Collective duration alone does not separate them |

All eight ranks recorded 44,457 instances of `mcclKernel_AllReduce_FC8_LL_Sum_mccl_bfloat16`, exactly 87 per 511 decode iterations. Their total durations per step, in rank order, were 1.120, 1.152, 1.353, 1.319, 1.397, 1.141, 1.499 and 1.170 ms. These are per-rank durations of the same collectives, not additive node time. They do not reproduce the extreme rank-3-versus-other-ranks skew in the older eager preview trace.

### Largest device rows

Rank 3's built-in profiler table is `/root/deepseek-w8a8/profiles/batch1-20261114-graph/profiler_out_3.txt`. Approximate milliseconds per decode below divide capture totals by 511; a few rows include prefill, so these are attribution estimates, not an exact decode-only decomposition. The profiler truncates some kernel names.

| Kernel or operation | Approx. ms/step | Calls in capture | Note |
| --- | ---: | ---: | --- |
| Four largest `mctlass::...MacaGemm` rows | 2.29 | 65,919; 21,973; 43,989; 22,016 | Mixed matrix operations; the names are truncated, so which rows are expert GEMMs is an open question |
| `mhc_pre_big_fuse_with_norm` and `mhc_fused` | 1.84 | 43,520; 43,435 | mHC and fused normalization |
| MCCL all-reduce, low-latency variant | 1.32 | 44,457 | Includes wait for peers |
| `topKPerRowDecode<512,...>` | 1.30 | 10,731 | Sparse attention index selection |
| Device-to-device `Memcpy HtoA` | 1.11 | 44,500 | Trace label; inspect graph and collective placement before assigning cause |
| Sparse MLA `flash_fwd_splitkv_sparse_mla_kernel` | 0.84 | 21,973 | Attention |
| `moe::topkGatingSoftplusSqrt` | 0.70 | 20,480 | Expert routing |
| Three largest `dynamic_scaled_int8_quant` rows | 0.84 | 66,048; 54,763; 44,032 | Activation quantization; includes some prefill |
| `moe_align_block_size_kernel` | 0.27 | 22,016 | Routing preparation |
| `_fused_q_kv_rmsnorm_kernel` | 0.13 | 22,016 | One norm-related row, not all normalization |

The table is a set of observed expensive rows, not an exhaustive or mutually exclusive partition.

## Bandwidth and interpretation

Using the prior model-level assumption of 13 billion activated parameters, 1.046 bytes per parameter and perfect eight-way balance gives approximately 1.699 GB of useful active weights per GPU per token. At 15.556 ms this is **109 GB/s per GPU**, about **9.1–9.5%** of the workspace's 1.146–1.201 TB/s single-device streaming-copy measurements. This is a weight-only useful-byte proxy: it counts active weights, and leaves KV reads, scales, replication, actual mixed precision, cache reuse and intermediate traffic outside the figure. The denominator is the workspace's own streaming-copy measurement; a percentage of vendor peak awaits a primary vendor figure for C550 HBM bandwidth. See [utilization analysis](../../docs/reports/20261114-deepseek-v4-flash-batch1-utilization.md).

## Priorities and possible gains

The following are hypotheses ranked by the observed rank-3 row totals, not demonstrated wall-time savings. Illustrative savings assume the indicated rows lie on the critical path, do not overlap other work, and are halved; those assumptions require timeline validation.

1. **MCTlass matrix kernels:** the four largest rows total about 2.29 ms/step. Identify the exact kernels and shapes, then investigate batch-1 GEMV and expert fusion with MetaX. Halving those rows would have an illustrative upper-bound effect of about 1.15 ms/step.
2. **mHC and fused normalization:** the two rows total about 1.84 ms/step. Investigate fusion or faster kernels with the vendor. Halving their recorded durations would imply at most roughly 0.92 ms/step under the stated assumptions.
3. **Sparse index top-k:** 1.30 ms/step. Investigate the 512-entry selection kernel and its launch count. A hypothetical 50% reduction is about 0.65 ms/step before overlap and side effects.
4. **TP collectives:** 1.12–1.50 ms/step per rank. Align rank timelines to distinguish arrival skew from transfer and determine whether fewer collectives or faster small-message communication would help. Halving the rank-3 duration gives an illustrative 0.66 ms/step.
5. **Quantization and routing:** the three listed quantization rows total about 0.84 ms/step, and the listed gating row about 0.70 ms/step. Fusion could reduce launches and intermediate traffic.

Speculative decoding may reduce target-model steps per output token, but the previous DSpark attempts failed in this runtime. The [prior research](../../docs/reports/20261113-deepseek-v4-flash-batch1-optimization.md) records a vendor PR's 123–148 tokens/s on a different W4A8 TP4 configuration; that is not a prediction for this W8A8 TP8 server. Do not retry the previously failed configurations in [batch1-attempts.md](../20261113-c550-deepseek-v4-flash-0731-throughput-tuning/batch1-attempts.md).

## Evidence and reproducibility

Raw evidence remains on the host under `/root/deepseek-w8a8/bench/tput/profile-{baseline,graph,eager-unprofiled,eager}-20261114/` and `/root/deepseek-w8a8/profiles/batch1-20261114-{graph,eager}/`. The graph server log is `/root/deepseek-w8a8/logs/vllm-20261114-012711.log`; the eager log is `/root/deepseek-w8a8/logs/vllm-20261114-013302.log`. Raw-file SHA-256 entries, including remote paths, are in `raw-files.sha256`. The benchmark's telemetry invokes `mx-smi`; the vendor `mcTracer` 3.8.2.6 was present and its help was inspected, but was not attached. The graph trace already contains device rows, and an earlier attach attempt failed. No hardware-counter bandwidth capture was made. [MetaX's mcTracer manual](https://developer.metax-tech.com/api/client/document/preview/676/split_files/mctracer.html) describes its attach and command-wrapping modes; [vLLM's profiling guide](https://docs.vllm.ai/en/v0.28.0/contributing/profiling/) describes its profiling facilities.

Tool SHA-256 values: `serving_sweep.py` `349583266d746a8a8b61575f818d0a36530ba76afeaaaf42df5c750ddf96b78b`; `dsctl.sh` `93488977cba10ebf1d8763ec07c9238456cdcbede932a524d696f2e266120e3f`; model profile `e5cc3a2e9ffe0ac6fffb485922c1ee5a5c5ef350a2e3602ba048dea9d1a31143`; `/opt/mxdriver/bin/mx-smi` `0dbbf327696ad75b8114fa33c40bb9a1862edc87403c495cb18b28878cde23cd`.

Commands executed on the host, from `/root/deepseek-w8a8` unless shown otherwise:

```bash
cd /root/deepseek-w8a8/bench
python3 serving_sweep.py --dataset tput/b1.jsonl --output tput/profile-baseline-20261114 --concurrency 1 --effort low --max-output-tokens 512
cd /root/deepseek-w8a8
./dsctl.sh stop
MODEL=deepseek-v4-flash-0731-w8a8 EXTRA_ARGS='--profiler-config.profiler=torch --profiler-config.torch_profiler_dir=/root/deepseek-w8a8/profiles/batch1-20261114-graph --profiler-config.torch_profiler_with_stack=false' ./dsctl.sh start
cd bench
head -n 1 tput/b1.jsonl > tput/profile-one-20261114.jsonl
curl -fsS -X POST http://127.0.0.1:8000/start_profile
python3 serving_sweep.py --dataset tput/profile-one-20261114.jsonl --output tput/profile-graph-20261114 --concurrency 1 --effort low --max-output-tokens 512
curl -fsS -X POST http://127.0.0.1:8000/stop_profile
cd ..
./dsctl.sh stop
MODEL=deepseek-v4-flash-0731-w8a8 EXTRA_ARGS='--enforce-eager --profiler-config.profiler=torch --profiler-config.torch_profiler_dir=/root/deepseek-w8a8/profiles/batch1-20261114-eager --profiler-config.torch_profiler_with_stack=false' ./dsctl.sh start
cd bench
python3 serving_sweep.py --dataset tput/profile-one-20261114.jsonl --output tput/profile-eager-unprofiled-20261114 --concurrency 1 --effort low --max-output-tokens 512
curl -fsS -X POST http://127.0.0.1:8000/start_profile
python3 serving_sweep.py --dataset tput/profile-one-20261114.jsonl --output tput/profile-eager-20261114 --concurrency 1 --effort low --max-output-tokens 512
curl -fsS -X POST http://127.0.0.1:8000/stop_profile
cd ..
./dsctl.sh stop && MODEL=deepseek-v4-flash-0731-w8a8 ./dsctl.sh start
```

The final stop timed out, so the command following `&&` was not executed. For per-rank graph collective durations, each rank trace was processed with `zcat "$f" | grep -A1 mcclKernel_AllReduce_FC8_LL | grep dur | awk '{s+=$4;n++} END {print n,s}'`; the summed `dur` values are microseconds. Graph and synchronization marker counts used `zcat`, `grep -E -o`, `sort`, and `uniq -c` on rank 0. No model-file integrity checks were performed while staging or loading.


## Restore, 14 November

The normal DeepSeek 0731 W8A8 server was restored from the live RAM copy held by keeper PID 7788, with no startup overrides and no model-file integrity checks. It reached health at 03:07:25, 125 seconds after startup at 03:05:19. The vLLM API server PID is **476575**. The optimized profile uses TP8, a 1,048,576-token context, 384 sequences, 0.90 GPU memory utilization, async scheduling and FULL_DECODE_ONLY graphs. Both RAM keepers remained alive.

A low-effort chat request answered `1234 × 5678 = 7,006,652`. The unchanged batch-1 benchmark used eight requests from `tput/b1.jsonl`, concurrency 1, low reasoning effort and a 512-token output cap. It measured **62.896 output tok/s**, estimated TPOT p50 **15.569 ms** and p95 **15.663 ms**, and first generated text p50 **175.510 ms**. All eight requests reached the output cap. Raw records remain in `/root/deepseek-w8a8/bench/tput/restore-20261114/`; their hashes are in `raw-files.sha256`.

```bash
cd /root/deepseek-w8a8
MODEL=deepseek-v4-flash-0731-w8a8 ./dsctl.sh start
cd bench
python3 serving_sweep.py --dataset tput/b1.jsonl --output tput/restore-20261114 --concurrency 1 --effort low --max-output-tokens 512
```
