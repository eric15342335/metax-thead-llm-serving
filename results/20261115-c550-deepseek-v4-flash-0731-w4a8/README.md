# DeepSeek V4 Flash 0731 W4A8 on four C550s

Run date: 15 November 2026, Asia/Singapore. SSH port: 30831. Status: deployment and performance benchmarks complete; retrieval acceptance failed. Further tests stopped at the user's request. Service and RAM checkpoint remain live. Performance measurement began at 05:45 SGT; chart headers show UTC.

Four C550s reached 3,160 generated tok/s and completed the 1M performance request. All 80 uncapped general-prompt responses finished with nonempty answers. The dedicated 32K retrieval test scored 0/4: two requests exhausted 8,192 generated tokens without an answer, and two returned wrong values. The 1M context limit describes input capacity; retrieval failed the 32K test in this configuration.

## Deployment

The stock MetaX vLLM 0.28.0 runtime serves `deepseek-v4-flash-0731-w4a8` on four MetaX C550 64 GiB GPUs. Arithmetic acceptance returned `258`, finished naturally, and passed. The API listens on `127.0.0.1:8000`.

| Setting | Value |
| --- | --- |
| Checkpoint | `metax-tech/DeepSeek-V4-Flash-0731-W4A8` |
| Revision | `84ad96d524bd78c06474fbe6ee3e0e030799703b` |
| Torch | `2.10.0+metax3.8.2.2` |
| vLLM / plugin | `0.28.0` / `0.28.0+g666b8f.d20260929.maca3.8.2.401.torch2.10.0` |
| MACA / kernel driver | `3.8.2.6` / `3.8.30` |
| Parallelism | TP4, multiprocessing executor |
| Interconnect | MetaXLink between every GPU pair; all four devices report NUMA node 1 affinity |
| Weight format | compressed-tensors; INT4 MoE weights, INT8 linear weights, dynamic per-token INT8 activations; configured exclusions remain unquantized |
| KV cache | BF16, block size 256 |
| Context limit | 1,048,576 tokens |
| Scheduler | 256 sequences, 4,096 batched tokens, async scheduling |
| GPU memory utilization | 0.85 |
| Graphs | `FULL_DECODE_ONLY` |
| Speculative decoding | Disabled |
| Default reasoning | `max`; benchmark requests explicitly use `low` |

The existing completed checkpoint was reused from the authorized tenant directory. The controller staged it into sealed RAM files under `/root/deepseek-w8a8/`, waited for READY, and kept the keeper alive throughout startup. No checkpoint integrity checks were added or run during either loading step. Loading weights from RAM took 25.07 seconds; startup, including first-use kernel compilation and graph capture, took 255 seconds. The runtime reports 36.57 GiB of model memory per GPU, 12.85 GiB available KV memory, and 1,217,896 cache tokens (1.16 requests at the configured maximum context). These are startup allocations, not measured simultaneous-request guarantees.

The runtime uses its default W4A8 MoE configuration because its expected tuned configuration file is absent. This run measures that installed path. No runtime source patch or DSpark workaround was applied.

## Host maintenance and nvtop

The user explicitly authorized a full Ubuntu upgrade and installation of C550-enabled nvtop. The inspected and executed `apt-get full-upgrade --no-remove` upgraded 87 packages, removed none, and left MACA and the kernel driver at their original versions. The shared `lib/server-packages.sh` then installed 180 prerequisite packages, with no further upgrades or removals. A post-upgrade torch BF16 GPU matrix multiplication passed. No reboot was performed.

Huawei Cloud's apt mirror refused connections; the existing package helper's `APT_MIRROR` setting selected USTC for the successful retry. Package plans, before/after inventories and install logs are retained here.

nvtop 3.3.2 was built from upstream commit `71094a9f7dfbfe7cbe9faebfdf055e580a034283` with `METAX_SUPPORT=ON`. The build used 77 concurrent jobs, matching the container CPU quota despite 224 visible CPUs. `/usr/local/bin/nvtop` links to `/root/nvtop/build/src/nvtop`; `nvtop -s` identified all four MXC550 devices. See [nvtop install receipt](nvtop-install.txt), [device listing](nvtop-devices.txt), and build log. The build follows the [pinned upstream CMake source](https://github.com/Syllo/nvtop/blob/71094a9f7dfbfe7cbe9faebfdf055e580a034283/CMakeLists.txt).

## Benchmark method

The performance run reproduces the [13 November W8A8 suite](../20261113-c550-deepseek-v4-flash-0731-comprehensive/README.md) through the existing shared tools:

- Short prompts: 1, 2, 4, 8, 16, 32, 64, 128, 256 and 384 concurrent clients; two waves per level, at least 16 requests; 400-word explanation requests; 512 generated-token cap.
- Context matrix: approximately 4K, 16K, 64K, 131K and 262K tokens at 1, 2 and 4 clients, four requests per case; 256 generated-token cap. A separate 1M-token case uses one client and one request.
- Context prompts repeat RFC 9293 and contain three planted retrieval records. The running server's tokenizer measures prompt lengths. Requests have distinct first lines within each case; first lines can repeat across context-length stages.
- Requests use thinking enabled, low reasoning effort, temperature 1.0, top-p 1.0 and seed 42. Generated-token metrics include reasoning. TTFT measures first generated text; estimated TPOT uses usage counts and first/last stream-text times. A stream event can contain multiple tokens.
- Each case retains per-request streams, before/after Prometheus snapshots and host/GPU telemetry. Manifests record arguments, model, runtime version and tool hashes. The local quality gate passed Ruff, formatting, Pylint, strict mypy, pyscn and duplicate checks for the four benchmark/report tools; 12 collector/matrix unit tests passed. The controller and profile passed remote Bash syntax checks.

The 512- and 256-token caps make the main matrix a serving-performance test. Retrieval correctness requires completed answers and is evaluated separately. Low-concurrency p95 values use small samples. Comparisons with the earlier W8A8 run change GPU count, quantization and scheduler settings together; they describe deployment outcomes and do not isolate quantization effects.

Prometheus recorded 512 cached input tokens in the 16K/single-client case, 0.79% of its 64,480 input tokens. All other completed main-matrix cases recorded zero cache hits. The corresponding prior W8A8 case recorded 1,024 cached tokens (1.59%). Both runs used the same benchmark code. The saved counters identify this small cross-stage cache reuse; the runs are not uniformly cold-cache measurements.

## Short-prompt results

The ten short-prompt cases completed 1,824 requests and generated 933,888 tokens. Every request reached the 512-token cap. No preemptions occurred. Peak aggregate output was 3,160 tok/s at 384 clients; 256 clients already reached 3,139 tok/s and kept p95 TTFT at 1.05 seconds. At 384 clients, p95 TTFT rose to 41.77 seconds as excess requests waited behind the 256-sequence cap.

| Clients | W4A8, four C550s (tok/s) | Prior W8A8, eight C550s (tok/s) | W4A8 share of prior output | Output per GPU, relative to prior |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 58.94 | 63.07 | 93.45% | 1.87x |
| 32 | 989.11 | 998.00 | 99.11% | 1.98x |
| 64 | 1,580.86 | 1,585.90 | 99.68% | 1.99x |
| 128 | 2,307.83 | 2,349.74 | 98.22% | 1.96x |
| 256 | 3,139.28 | 3,306.11 | 94.95% | 1.90x |
| 384 | 3,160.13 | 3,814.74 | 82.84% | 1.66x |

At one client, estimated TPOT was 16.6 ms, equivalent to 60.1 decode tok/s; aggregate output including prefill was 58.94 tok/s. At 256 clients, TPOT was 80.0 ms and each active request decoded at about 12.5 tok/s. The 384-client result measures queued service with at most 256 running sequences.

![Aggregate and per-request throughput](concurrency.png)

The sampled short-run KV occupancy reached 85.8%, and GPU memory use was 59,470 MiB per card (58.1 GiB). The conservative sequence limit preserved cache headroom for this 512-token-cap workload. Longer answers and prompts consume more cache. Raising the limit or memory utilization is a separate tuning experiment.

Across 1,860 device-memory telemetry samples, the high-water mark was 65,304 MiB of 65,536 MiB, leaving only 232 MiB at that observation. After tests stopped, each card used 63,174 MiB (61.7 GiB), and the container used 206 GiB of its 699 GiB limit. Treat the 0.85 flag as a planning budget and assess headroom from actual use. The sampled peak leaves little room for higher memory utilization; transient peaks between the ten-second samples were not measured. See [resource audit](resource-audit.json) and [stopped-test serving state](serving-state.txt).

See [full numeric tables](tables.md) for all ten concurrency levels and latency percentiles. The prior run used a 384-sequence cap and 0.90 memory utilization; this run uses 256 and 0.85. The per-GPU column divides observed output by device count.

## Context and correctness results

All fifteen performance cases through 262K completed without preemptions. One-client decode stayed near 57 to 61 tok/s as context grew; TTFT rose with prefill work.

| Prompt tokens | W4A8 TTFT p50 (s) | Prior W8A8 TTFT p50 (s) | W4A8 TPOT p50 (ms) | W4A8 decode (tok/s) |
| ---: | ---: | ---: | ---: | ---: |
| 3,986 | 0.54 | 0.41 | 16.4 | 61.1 |
| 16,120 | 2.25 | 1.73 | 16.4 | 60.9 |
| 64,104 | 10.37 | 8.33 | 17.2 | 58.0 |
| 131,132 | 25.67 | 21.54 | 17.6 | 56.9 |
| 262,020 | 68.48 | 60.31 | 17.6 | 56.9 |
| 998,863 | 655.32 | 624.85 | 18.4 | 54.3 |

At four concurrent 262K prompts, TTFT p50 was 170.69 seconds and p95 was 262.76 seconds. Estimated TPOT rose to 413.5 ms because the stream timing includes waits while other requests prefill. All four requests were eventually running together, with no preemptions; temporary capacity waits occurred during admission. Four requests completed in 277.94 seconds in total.

The 4K and 16K one-client cases had much slower first requests than subsequent requests, producing p95 TTFT values near 11.8 seconds. The cause was not isolated.

![Prefill and decode against context length](context.png)

The 1M request took 660.02 seconds end to end, including 655.32 seconds before its first generated text. It generated 256 tokens before reaching the performance cap. Prefill was 4.9% slower than the prior eight-GPU run, and decode was 54.3 tok/s versus 57.9 tok/s. One request was measured in each run.

The completed 26-case performance suite contains 1,885 requests and 948,783 generated tokens. Raw streams, summary totals and server prompt/generation counters agree in every case. See the [main accounting audit](main-evidence-audit.json) and [1M audit](one-million-evidence-audit.json). All cases had zero preemptions. The initial zero-cache assumption and observed exception are preserved in [cache-control audit](cache-control-audit.json).

## Natural-answer results

The original 16 varied engineering prompts ran without an output-token cap at 1, 2, 3, 4 and 8 clients. All 80 responses stopped naturally and contained final-answer text. They generated 195,910 tokens, including reasoning. Per-request usage, summaries and server prompt/generation counters agree in every case; preemptions and prefix-cache hits were zero. See [natural-answer accounting audit](natural-evidence-audit.json).

| Clients | Generated tokens | Output tok/s | TTFT p50 (s) | First answer p50 (s) | Total latency p50 (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 36,523 | 59.6 | 0.17 | 18.35 | 38.71 |
| 2 | 37,993 | 113.4 | 0.19 | 13.58 | 38.57 |
| 3 | 43,810 | 153.6 | 0.19 | 25.71 | 49.13 |
| 4 | 39,074 | 181.5 | 0.19 | 20.34 | 45.04 |
| 8 | 38,510 | 317.0 | 0.21 | 24.78 | 48.64 |

First generated text is usually reasoning. Final-answer text arrived substantially later: at one client, its median was 18.35 seconds despite a 0.17-second TTFT. Output lengths varied across concurrency levels, so this sweep measures complete-response service behavior; the fixed-cap matrix provides the controlled generation-throughput comparison. The general prompts have no automatic semantic-quality score.

## Retrieval failure and remaining coverage

The dedicated 32K test used the same RFC workload with a larger 8,192-token generation budget and low reasoning effort. All four recorded prompts contained the three expected codes and used 32,771 input tokens, including chat formatting. Exact-field JSON grading found no correct response:

| Request index | Finish | Generated tokens | Final answer |
| ---: | --- | ---: | --- |
| 0 | Length limit | 8,192 | Empty |
| 1 | Natural stop | 59 | `{"alpha":"MUST","beta":"SHALL","gamma":"MUST NOT"}` |
| 2 | Length limit | 8,192 | Empty |
| 3 | Natural stop | 43 | `{"alpha":"Cedar-4","beta":"Cedar-4","gamma":"Cedar-4"}` |

Expected JSON: `{"alpha":"RIVER-8427","beta":"CEDAR-5193","gamma":"ORBIT-2068"}`. The two length-limited requests supply no completed answer to grade; the two natural stops demonstrate incorrect retrieval independently of that cap. Their reasoning claimed the records were absent or substituted unrelated RFC terms. The cause has not been isolated.

The four-client case had started when the experiment was stopped and has no completed response records. Raw partial files remain intact. The benchmark process was terminated, the queue wrapper was already terminated, the API remained healthy, and RAM keeper 7803 stayed alive. No runtime patch or serving-setting change followed the failure. See [exact-answer and input audit](retrieval-partial-audit.json).

The user authorized continuation and requested online research before diagnostic changes. The resumed 32K/four-client case returned zero exact answers. Shorter 4K/16K controls scored 1/4 and 0/4; the rendered prompt retained all expected codes. A graph-disabled probe also stopped naturally with a wrong answer, so graph replay is not necessary for this failure. Original serving settings were restored. See [diagnostic research and results](diagnosis.md) and [completed-control accounting](diagnostic-accounting-audit.json).

The subsequent uncapped request used 131,121 input tokens, no request output limit and no checkpoint-defined output limit. It generated 66,255 tokens without finishing before the user requested "Stop and report. Wrap things up soon." The benchmark was terminated at 14:58:46 SGT, after about 21 minutes; the server cancelled the disconnected request and returned to zero active/waiting requests. This is an interrupted request. The collector saves generated text only after completion, so no response text was flushed for this request; telemetry, server counters and the empty response file are preserved. The original collector status remains unchanged, with a separate [stop receipt](uncapped-131k/stop-receipt.json) recording termination.

No further tests ran after the stop instruction. Uncapped 262K/1M and the two four-simultaneous near-295K rounds remain unrun. The 1M performance test completed earlier, with its 256-token generation cap.

## Conclusions

Four C550s provide useful generation throughput with this W4A8 deployment, but the configuration has not passed retrieval acceptance.

Output caps explain truncated responses but cannot explain naturally stopped wrong answers. Disabling graph replay also produced a naturally stopped wrong answer. The root cause remains unresolved among the checkpoint export, quantized execution, attention/runtime implementation and task behavior. The separate W8A8/PPU deployment passed the same workload family, but changes several variables.

The final scope reflects the user's instruction to stop and report. The original graph profile is restored, the API is healthy, no benchmark remains active, and the RAM keeper remains alive. See [final server state](final-serving-state.txt).

## Run the deployed service

```bash
cd /root/deepseek-w8a8
MODEL=deepseek-v4-flash-0731-w4a8 bash dsctl.sh status
MODEL=deepseek-v4-flash-0731-w4a8 bash dsctl.sh start
MODEL=deepseek-v4-flash-0731-w4a8 bash dsctl.sh test
nvtop
```

The controller reuses a live READY RAM stage. After an instance restart it must stage the checkpoint again before inference. SSH ports change when the instance restarts.

## Evidence

Preflight, complete performance/natural-answer evidence, and the partial retrieval run are present locally. Charts are available as PNG/SVG, with full numeric tables and accounting audits. SHA-256 records for all 186 raw files in this run are in `projects/deepseek/raw-files.sha256`. [Topology](topology.txt) records the native read-only device/link queries. The full stopped-run archive matched its remote SHA-256 after transfer; see [transfer receipt](transfer-receipt.json). The updated runbook is installed beside the remote controller. No commit was requested.

The recorded benchmark invocations used `/root/benchmarks/` as the working directory. Each output directory must be new for a repeat:

```bash
python -u bench_matrix.py --output /root/results/0731-w4a8/matrix --context-source rfc9293.txt --context-targets 4000,16000,64000,131072,262144
python -u bench_matrix.py --output /root/results/0731-w4a8/matrix-1m --short-levels "" --context-source rfc9293.txt --context-targets 1000000 --context-levels 1 --context-requests 1
python -u serving_sweep.py --dataset real_queries_20261027.jsonl --output /root/results/0731-w4a8/natural --concurrency 1,2,3,4,8
python -u bench_matrix.py --output /root/results/0731-w4a8/correctness-32k --short-levels "" --context-source rfc9293.txt --context-targets 32768 --context-levels 1,4 --context-requests 4 --context-max-output 8192
```

Tool identities are recorded in tool hashes (`tool-sha256.txt`, since deleted), the matrix manifests and [plot render receipt](plot-render.json). The query-set hash (`real-query-dataset.sha256`, since deleted), [model download receipt](download-receipt.json), [serving profile](profile.env), package inventories and server/RAM-stage logs complete the provenance. Local Git Bash failed to start, so Bash syntax checks ran on the server and transfers used Windows OpenSSH directly.
