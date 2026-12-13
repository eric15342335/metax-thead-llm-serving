# DeepSeek V4 Flash 0731 W8A8 on four PPUs

15 November 2026, Asia/Singapore (UTC+08:00). Server: SSH port 31949.

## Use the deployed model

1. Open the SSH tunnel in [Connect from your PC](#connect-from-your-pc).
2. Send requests to `http://127.0.0.1:8000/v1` with model `deepseek-v4-flash-0731-w8a8`.
3. After an instance restart, follow [Restart from RAM](#restart-from-ram). Keep the RAM stager alive while serving.

The four PPU-ZW810 devices serve the model with SGLang and a 224-request running limit. The API and RAM keeper were live at the final check on 15 November.

## Results at a glance

- **Throughput:** the full warmed sweep reaches 3,685 generated tokens/s at 224 clients and 3,462 tokens/s at 384 clients. The initial capacity sweep reached 3,687 and 3,488 respectively; its 384-client result is 26.3% above the initial 128-request running limit.
- **Retrieval:** all 41 larger-budget checks passed, including a 998,863-token prompt. That request took 492 seconds to first text and 500 seconds in total.
- **Natural answers:** all 48 real-query requests finished with nonempty answers.
- **Coverage:** 68 cases, 7,875 requests and 4,082,789 generated tokens, including the original 49 cases, six C4/C8 repeats and thirteen broader timing-audit cases. Raw responses, summaries and server counters agree.
- **Stability:** the selected configuration logged no cache-full or retraction events. The discarded 384-request configuration logged 599 request-retractions.

For throughput and queueing, read [Running-limit comparison](#running-limit-comparison). For answer checks, read [Correctness and natural completions](#correctness-and-natural-completions).

## Model, hardware and runtime

| Item | Observed configuration |
| --- | --- |
| Host | `i4p--055fc35c46f8-yeyatuyxaj`, Ubuntu 24.04.2 LTS, 192 logical CPUs |
| Accelerators | 4x PPU-ZW810, 98,304 MiB each; all accelerator pairs report NV1 in the topology matrix |
| Host/container memory | About 2 TiB host RAM; container limit 699 GiB |
| Model | `metax-tech/DeepSeek-V4-Flash-0731-W8A8`, revision `d657939f0fda8be6a8572339bc1e2b2db0a897ab` |
| Provenance | Existing completed-download receipt, saved as `checkpoint-provenance.json` |
| Runtime | SGLang 0.5.17, torch 2.11.0, sglang-kernel 0.4.5, DeepGEMM 1.1.0+dev162.g6d05d91f9, triton 3.6.0+gitc6a4cb0f |
| Quantization | Original INT8 W8A8 weights; BF16 model dtype and excluded `wo_a` layers; FP8 E4M3 KV cache |
| Parallelism and memory | TP4, static memory fraction 0.90, selected running cap 224 |
| Context and prefill | Configured context 1,048,576; chunked prefill 4,096; `max_prefill_tokens` 16,384 |
| Scheduling/graphs | Full decode graphs through batch 224; prefill graphs, overlap scheduling, custom all-reduce and shared-expert fusion disabled |
| API | Server loopback `http://127.0.0.1:8000/v1`, model `deepseek-v4-flash-0731-w8a8` |

The checkpoint resides in the authorized tenant subtree `$MODEL_STORE/deepseek-v4-flash-0731-w8a8`. The shared RAM stager copied 61 files totaling 286.48 GiB into sealed memfds in 210.69 seconds. Every launch loaded weights from `/root/deepseek-ppu/model-ram`, held by keeper 8727. The stager was unchanged, and model-file integrity verification stayed disabled during staging and device loading.

The model-load log reports a 69.06 GiB memory delta per device. The selected configuration allocates 185,088 sliding-window cache slots. The 224-request limit controls how many requests the scheduler admits; available cache determines how many long contexts fit together.

## Short-prompt throughput and cap selection

Use the full warmed sweep below to assess the deployed 224-request configuration. C4, C8 and C16 delivered 219, 382 and 650 output tok/s. The earlier C8 and C16 points included first-use compilation stalls. The new sweep repeats every original short-prompt concurrency level and adds 224 clients, using the same 512-token generation cap, two waves and at least sixteen requests per level.

![Full warmed concurrency sweep, selected 224-request running limit](warm-audit/concurrency.png)

Exact timings are in [warm-audit/tables.md](warm-audit/tables.md). This is a separate experiment from the 128-request baseline: the running limit and graph configuration differ, so changes between the two curves cannot all be assigned to compilation. The three C4/C8 repeats below independently confirm warmed scaling.

### Original baseline, including first-use compilation

The baseline uses clients 1, 2, 4, 8, 16, 32, 64, 128, 256 and 384, with two waves per level and at least sixteen requests. Requests ask for about 400 words and have a 512-token generation cap. Throughput includes reasoning and final-answer tokens.

At one client, graph decoding produced 67.37 output tokens/s, median time to first text (TTFT) of 0.200 seconds and estimated time per output token (TPOT) of 14.44 ms. Eager decoding produced 5.29 tokens/s and TPOT of 169.21 ms with a 128-token cap. The output caps differ, but the per-token timing strongly favors graph decoding.

![Baseline concurrency sweep, 128 running requests; cold compilation included](concurrency.png)

### Why C8 initially looked as slow as C4

The initial C4 and C8 throughput figures include the entire request interval, including first-use compilation. Both generated 8,192 tokens: C4 took 40.686 seconds (201.35 tok/s), while C8 took 40.064 seconds (204.47 tok/s). They understate warmed decoding capacity, especially at C8.

In the C8 case, the first eight requests took about 29.44 seconds each. Seven waited about 18.37 seconds for their first text. The next eight finished in about 10.61 seconds each. The complete baseline server log records DeepGEMM INT8 kernel compilation between 06:15:48 and the seven-request prefill at 06:16:04. The original graph therefore includes compilation stalls; its C8 point should not be read as steady decoding throughput. C16 also has a slow first wave, so its original point needs the same caution.

Three follow-up runs on the selected 224-running-request configuration show the expected scaling:

| Repeat | C4 output tok/s | C8 output tok/s | C8 / C4 |
| ---: | ---: | ---: | ---: |
| 1 | 217.18 | 381.00 | 1.75x |
| 2 | 215.45 | 381.13 | 1.77x |
| 3 | 216.05 | 381.59 | 1.77x |

Median aggregate throughput is 216.05 tok/s at C4 and 381.13 tok/s at C8, a 1.76x increase. Each condition uses the original short-query generator, sixteen requests and a 512-token cap. These are client-concurrency tests, not forced fixed-size GPU batches. They run on the current 224-request configuration, while the original matrix used 128. No server restart or runtime change was needed. Prefix caching stayed enabled and prompts were repeated between rounds; the follow-up measures a warmed server. Its raw requests, telemetry, exact commands and tool hashes are under [warm-check/](warm-check/).

The six C4/C8 cases add 96 requests and 49,152 generated tokens to the original suite. All six pass raw/summary/server accounting in [warm-check/accounting.csv](warm-check/accounting.csv). Their evidence and the complete baseline log pass transfer checks in [warm-check/transfer-verification.csv](warm-check/transfer-verification.csv). The broader warmed sweep and focused context repeats add another thirteen cases, 2,280 requests and 1,164,653 generated tokens. Keep warmed timings separate from the original measurements, which retain first-use costs.

Above 128 clients, the baseline queues requests. Throughput levels off while TTFT grows. At 384 clients, median TTFT was 47.89 seconds and median request latency was 71.0 seconds. Full results are in [tables.md](tables.md).

### Running-limit comparison

These runs use the same short-query generator and 512-token generation cap. Retractions are counted from rank-zero logs; one request can be retracted more than once.

| Running cap | 128 clients | 224 clients | 256 clients | 384 clients | Retractions in sweep |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline, cap 128 | 2,635 | n/a | 2,748 | 2,762 | 0 |
| Trial, cap 384 | 2,708 | n/a | 3,230 | 2,728 | 599 |
| Selected, cap 224 | 2,699 | 3,687 | 3,265 | 3,488 | 0 |

Raising the running limit from 128 to 384 shrank the sliding-window pool from 203,520 slots to 154,624. The 256-client case then logged 110 request-retractions, and the 384-client case logged 489 while delivering 2,728 tokens/s. Reducing the running limit to 224 left 185,088 slots and removed retractions from the tested sweep. We chose 224 from the cache allocation estimate and kept it after that sweep passed.

At 384 clients, the selected configuration measured median TTFT of 30.36 seconds, median latency of 51.68 seconds and p95 latency of 60.71 seconds. Clients above the 224-request limit still queue. The chart's per-request decode speed excludes that queueing interval; dividing total throughput by offered clients gives a different measure.

The full warmed repeat delivered 3,308 tok/s at 256 clients, below its 3,685 tok/s at 224, and then 3,462 tok/s at 384. This dip persists after warmup. With only two waves, offered concurrency and the 224-request admission limit change how work queues and how the final batches drain.

![Selected profile capacity sweep](running224/concurrency.png)

## Long-context performance

The 128-request baseline covers ten short-prompt concurrency levels and sixteen context cases. Long prompts repeat RFC 9293 text with three planted records. Actual prompt counts are 3,986, 16,120, 64,104, 131,132, 262,020 and 998,863. Each context condition has four requests at concurrency 1, 2 and 4, except near 1M, which has one request at concurrency 1. These performance runs cap generation at 256 tokens.

![Baseline context matrix](context.png)

For one client, TTFT p50 increases from 0.30 seconds at 4K to 5.92 seconds at 64K, 15.50 seconds at 131K, 45.11 seconds at 262K and 493.24 seconds near 1M. Decode TPOT grows from 14.5 ms at 4K to 25.4 ms at 262K and 55.6 ms near 1M.

Concurrent prefill delays existing decodes. At 262K, estimated TPOT is 25.4 ms alone, 113.9 ms with two clients and 308.4 ms with four. Those timings include waiting while the scheduler prefills other requests.

The [prior C550 benchmark](../20261113-c550-deepseek-v4-flash-0731-comprehensive/README.md) measured 624.85 seconds TTFT and 17.3 ms TPOT near 1M, compared with 493.24 seconds and 55.6 ms here. This PPU stack prefills that workload faster and decodes it more slowly. The comparison changes device count, runtime, scheduling and KV dtype: four PPUs with SGLang/FP8 KV versus eight C550s with vLLM/BF16 KV.

### Focused repeats after the timing audit

The first 64K/C1 baseline request had TTFT 41.069 seconds; later requests took 5.865 to 5.942 seconds. The complete log shows compilation during that first prefill and during the last 131K/C4 prefill. Both conditions were repeated with the original 256-token budget on the warmed selected configuration.

| Condition | Original TTFT p95 (s) | Warmed TTFT p95 (s) | Warmed TTFT p50 (s) | Warmed TPOT p50 (ms) |
| --- | ---: | ---: | ---: | ---: |
| 64K, one client | 35.80 | 6.01 | 5.98 | 17.00 |
| 131K, four clients | 64.99 | 58.71 | 38.51 | 141.07 |

All four 64K answers were exact. At 131K, three answers finished naturally and were exact; one reached the 256-token performance cap and remains unscored. These repeats recorded zero prefix-cache token hits. The earlier 41/41 larger-budget retrieval result remains a separate acceptance test.

![Focused warmed context repeats, selected 224-request limit](warm-audit/context.png)

The focused chart contains two conditions, not a replacement full context matrix. The original full matrix above retains its cold-start observations and 128-request configuration. The two near-1M checks already agree closely, at 493.24 and 492.05 seconds TTFT.

## Correctness and natural completions

Arithmetic checks returned `258` for `17 * 19 - 65` in every successful serving configuration. The selected configuration finished naturally in 0.666623 seconds. The tool-call check returned `add_integers` with integer arguments `a=17`, `b=19`, and `finish_reason=tool_calls` in 1.589670 seconds. This checked call generation and argument parsing; the tool was not executed.

Retrieval scoring requires a natural stop and parsed JSON values `alpha=RIVER-8427`, `beta=CEDAR-5193`, `gamma=ORBIT-2068`. Of 61 baseline requests, 52 finished naturally and all 52 passed. Nine hit the 256-token performance cap and remain unscored. The baseline near-1M answer was correct, with TTFT of 493.24 seconds and total latency of about 505 seconds. `baseline-accuracy.csv` records each condition. All 26 baseline cases passed request and token accounting.

The selected-profile acceptance uses the original sixteen real queries at concurrency 1, 4 and 16 without an explicit output cap. All 48 requests finished naturally with nonempty answers. Generated tokens include reasoning; the answers were not individually graded for factual or code correctness.

| Clients | Natural stops | Generated tokens | Output tok/s | TTFT p50 (s) | First answer p50 (s) | Latency p95 (s) | TPOT p50 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16/16 | 40,278 | 68.38 | 0.221 | 18.73 | 72.93 | 14.48 |
| 4 | 16/16 | 36,345 | 215.62 | 0.224 | 15.86 | 76.67 | 17.80 |
| 16 | 16/16 | 39,318 | 349.48 | 0.475 | 27.23 | 105.56 | 23.22 |

With the selected configuration, we repeated 4K, 16K, 32K, 131K and 262K at concurrency 2 and 4, four requests per condition, allowing up to 4,096 generated tokens. All 40 finished naturally with the exact three-key JSON object. The near-1M repeat also passed: 998,863 prompt tokens, 146 generated tokens, TTFT 492.05 seconds, total latency 500.32 seconds and TPOT 55.33 ms. The selected configuration therefore passed 41/41 planted-record checks without truncation. Each condition is recorded in [selected-accuracy.csv](selected-accuracy.csv).

The complete selected-server log covers short overload, natural queries and long-context checks without a cache-full or request-retraction event. The cap-384 trial's 599 retractions are preserved separately.

## Resources and final service state

Telemetry recorded no monitor errors. During the selected short sweep, sampled device maxima were 90,538 MiB memory, 299.88 W power and 40 C. Across the two selected long-context runs, maxima were 98,154 MiB, 306.05 W and 43 C. Power is measured per device. The baseline near-1M run peaked at 98,200 MiB. [resource-summary.csv](resource-summary.csv) lists each run.

At the final state check, 15 November 2026 14:07:47 UTC+08:00, server PID 180569 and RAM keeper PID 8727 were alive. Cgroup `oom`, `oom_kill`, `max`, `high` and `low` event counts were all zero. The API returned HTTP 200 from `/health`; a further [health receipt](final-health.txt) records HTTP 200 at 14:11:29. The benchmarks had finished and the server remained on loopback port 8000. State records: [final-state.txt](final-state.txt), [final-server-info.json](final-server-info.json) and `final-server.log`.

The post-audit check at 14:45:09 again records the same live server and keeper, HTTP 200 and zero cgroup memory-event counts: [warm-context/final-state.txt](warm-context/final-state.txt).

## Startup settings and reproducibility

The existing MetaX vLLM controller targets C550 hardware. This PPU deployment uses the installed SGLang CLI and the shared RAM stager. Installed runtime sources and packages were left unchanged.

The following settings resolved the startup failures:

| Setting | Purpose/evidence |
| --- | --- |
| `--quantization w8a8_int8` | Installed SGLang explicitly accepts this loader for compressed-tensors metadata; its default compressed-tensors INT8 MoE selector targets NPU |
| `SGLANG_DSV4_FP4_EXPERTS=0` | Selects the INT8 expert layout explicitly |
| `SGLANG_OPT_FP8_WO_A_GEMM=0` | Preserves the export's BF16 excluded `wo_a` layers; the FP8 path otherwise fails its scale assertion |
| `--kv-cache-dtype fp8_e4m3` | The PPU DeepSeek V4 pool requires packed storage; BF16 KV failed `store_dtype == torch.uint8` |
| `SGLANG_SAIL_USE_ACEXT_CUDA=0` and DeepGEMM enabled | Installed ACEXT 1.1.0 is below SGLang's 1.5.1 requirement; the fallback lacked `sgl_kernel.int8_scaled_mm` |
| `SGLANG_JIT_DEEPGEMM_PRECOMPILE=0` | Uses on-demand compilation instead of exhaustive precompilation of 16,384 shapes; compiler caches are retained |

FP8 startup logs report default KV scaling factors of 1.0 because the checkpoint supplies none. All retrieval results above use those defaults. Cold compilation increased some first-request latencies, including the 4K probe and short C8/C16 cases. Those costs remain in the timings.

### Restart from RAM

1. Check whether the RAM keeper is alive and its `RAM_STAGE_READY.json` exists. A READY file left by a dead keeper is stale.
2. If the instance restarted, use the fresh-directory staging command below and wait for READY. Keep weights in RAM; do not load them directly from shared storage.
3. Start SGLang with the serving command and the live RAM directory. Keep its stager alive throughout serving.

The serving command runs in the foreground. The deployed instance already runs it in the background, so port 8000 must be free before starting another copy.

```bash
source /usr/local/PPU_SDK/envsetup.sh cuda
export OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME=/root/.cache/huggingface
export TORCH_EXTENSIONS_DIR=/root/.cache/torch_extensions
export SGLANG_SAIL_USE_ACEXT_CUDA=0
export SGLANG_SAIL_DEEPGEMM_DENSE=1 SGLANG_SAIL_DEEPGEMM_MOE=1
export SGLANG_OPT_FP8_WO_A_GEMM=0 SGLANG_DSV4_FP4_EXPERTS=0
export SGLANG_JIT_DEEPGEMM_PRECOMPILE=0 SGLANG_DSV4_REASONING_EFFORT=max
RAM=/root/deepseek-ppu/model-ram
python3 -B -m sglang.launch_server \
  --model-path "$RAM" --served-model-name deepseek-v4-flash-0731-w8a8 \
  --tp-size 4 --context-length 1048576 --max-running-requests 224 \
  --mem-fraction-static 0.90 --host 127.0.0.1 --port 8000 \
  --trust-remote-code --quantization w8a8_int8 --dtype bfloat16 \
  --kv-cache-dtype fp8_e4m3 --disable-overlap-schedule \
  --disable-custom-all-reduce --disable-shared-experts-fusion \
  --cuda-graph-backend-decode full --cuda-graph-backend-prefill disabled \
  --cuda-graph-max-bs-decode 224 --moe-runner-backend deep_gemm \
  --reasoning-parser deepseek-v4 --tool-call-parser deepseekv4 \
  --enable-metrics --chunked-prefill-size 4096 \
  --dist-timeout 1800 --watchdog-timeout 1800
```

For step 2, stage into a fresh directory under `/root/`. This keeps the old directories and evidence:

```bash
RAM="/root/deepseek-ppu/model-ram-$(date +%Y%m%d-%H%M%S)"
SOURCE=$MODEL_STORE/deepseek-v4-flash-0731-w8a8
nohup python3 -B -u /root/deepseek-ppu/scripts/ram_stage.py "$RAM" \
  --source "$SOURCE" > "$RAM.stage.log" 2>&1 &
KEEPER=$!
while kill -0 "$KEEPER" 2>/dev/null && [ ! -f "$RAM/RAM_STAGE_READY.json" ]; do sleep 2; done
kill -0 "$KEEPER" && test -f "$RAM/RAM_STAGE_READY.json"
```

Proceed only if the last command succeeds. In the serving command, replace the original `RAM=/root/deepseek-ppu/model-ram` assignment with the fresh `$RAM` path. Keep the stager alive. This sequence performs no model-file integrity verification. The saved `launch-smoke.sh` records an initial failed start; use the serving command above for this configuration.

### Connect from your PC

For PC access, open `ssh -N -L 8000:127.0.0.1:8000 -p 31949 root@<ssh-host>`, then use `http://127.0.0.1:8000/v1` with model `deepseek-v4-flash-0731-w8a8`.

Benchmark manifests contain exact arguments and tool hashes. `natural-command.json` and `acceptance-tools.sha256` cover the natural-query run. Benchmark requests explicitly set low reasoning effort; the server defaults to max. `plot-command.json` records the chart command and UTC+08:00 display offset.

## Measurement and evidence

TTFT ends at the first generated text, including reasoning. Estimated TPOT is the span between first and last text events divided by generated tokens minus one; a stream event may contain multiple tokens. Each context condition has only four requests, or one near 1M, so its tail percentiles describe a small sample.

Prefix caching remains enabled. Requests have distinct prefixes within each case. Generation counts are checked against SGLang's completion-length histogram sum and request count. The reporting tools preserve missing metrics as unknown, distinguish SGLang from vLLM version metadata, and count replicated retraction metrics only at TP0/PP0. The required quality gate passed, and all nine relevant unit tests passed; [plot-quality.json](plot-quality.json) records the tool hashes and checks.

| Evidence | Contents |
| --- | --- |
| `matrix/`, `matrix-1m/` | Complete 128-running baseline, requests, metrics, telemetry, calibrated prompts and manifests |
| `running384/`, `running224/` | Running-cap comparison and full request records |
| `natural/`, `correctness/`, `correctness-1m/` | Completed selected-profile natural-query and exact-retrieval acceptance |
| `warm-check/`, `warm-audit/`, `warm-context/` | Three C4/C8 repeats, the full warmed short sweep, focused context repeats and updated PNG/SVG plots |
| `environment.txt`, `package-versions.json`, `runtime-source.sha256`, `server-info-*.json`, launch logs | Host/runtime identity, startup conditions and serving settings |
| `tables.md`, PNG/SVG figures, accounting/accuracy CSV files | Readable results and derived audits |

All 68 cases pass [comprehensive-audit.csv](comprehensive-audit.csv). Every numeric summary field was recomputed from raw responses; stream-event order, usage arithmetic and independent server counters also pass. [timing-audit.md](timing-audit.md) records each anomalous pattern and its treatment. The original 49-case accounting remains in [all-accounting.csv](all-accounting.csv).

All 251 original remote result files match their local SHA-256 digests in [transfer-verification.csv](transfer-verification.csv), checked against `remote-output.sha256`. The C4/C8 follow-up verifies 35 transferred files; the broader audit verifies another 65 in [timing-audit-transfer.csv](timing-audit-transfer.csv), against `timing-audit-output.sha256`. These hashes cover benchmark evidence only; model files were not hashed. Raw evidence digests are appended to the project's `raw-files.sha256`.

`matrix-transfer-snapshot/` retains an initial transfer copy and is excluded from analysis. Original baseline manifests retain their `/version` HTTP 404 receipt; `server-info.json` independently identifies SGLang 0.5.17. The shared collector now falls back to `/get_server_info`. No runtime packages or sources were changed, no user data was deleted, and no commit was made.
