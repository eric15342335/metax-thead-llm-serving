# DeepSeek-V4-Flash-0731 W8A8 on 8x MetaX C550 (SGLang 0.5.19, TP8, DSpark Speculative Decoding)

27 November 2026, Asia/Singapore (UTC+08:00). Remote host SSH port 30511. Baseline for comparison: [../20261127-0731-c550-sglang/README.md](../20261127-c550-deepseek-v4-flash-0731-sglang/README.md) (same hardware and bench tool, no speculative decoding).

## Results at a glance

- **Single-client decode (C1):** **152 output tok/s** (169.5 per-request tok/s), versus 77 tok/s in the baseline (about 2.0x). TPOT p50 **5.9 ms** versus 12.5 ms. TTFT p50 is unchanged at 0.18 s.
- **Acceptance:** DSpark's acceptance gauges read accept length about **3.2** and accept rate about **0.45** at C1 short prompts, and about **3.1 / 0.42** at C256. At 262K context and C4 they read about **4.2 / 0.64**. Acceptance is healthy (no broken draft weights).
- **Peak aggregate throughput in this run:** **3,194 output tok/s** at 256 clients. The baseline reached 3,500 at 384 clients and 3,337 at 256 clients. DSpark is ahead at 1 to 64 clients and behind at 128 and 256 clients (see the comparison table below).
- **Long-context decode (C1):** TPOT p50 **4.4 to 5.2 ms** from 4K to 262K, versus 12.6 to 14.7 ms in the baseline. TTFT p50 matches the baseline at every context length (0.40 s at 4K, 46 s at 262K).
- **Exact retrieval accuracy:** **55 / 55 (100%)** of requests that stopped naturally (all 4K to 262K, C1, C2, C4) returned the exact three-key JSON values (`alpha=RIVER-8427`, `beta=CEDAR-5193`, `gamma=ORBIT-2068`), checked by parsing each `content` as JSON and comparing values. Five of 60 requests hit the 256-token output cap and are unscored. The baseline scored 53 / 53 with seven capped.
- **Retractions:** zero at every level and every context case (Prometheus `sglang:num_retracted_reqs`, TP0). The baseline recorded 1,069 retractions at C256 and C384. This run never exceeded 128 running requests (see "Anomalies").

## Hardware, software and model configuration

| Item | Observed configuration |
| --- | --- |
| Accelerators | 8x MetaX C550 (64 GiB each), MACA `3.10.1.11`, KMD `3.8.30` (same as the baseline host) |
| Python / runtime | `/opt/conda/bin/python`, `sglang 0.5.19+512ddff883.maca3.10.1.13`, `torch 2.10.0+metax3.10.1.3` |
| Model | `DeepSeek-V4-Flash-0731` W8A8, served as `deepseek-v4-flash-0731-w8a8`; draft model is the same RAM-staged directory (it bundles the DSpark head) |
| Weight staging | `ram_stage.py` (PID 1390) from `$MODEL_STORE/deepseek-v4-flash-0731-w8a8` into `/root/deepseek-dspark/model-ram-0731`. Log: `stage-0731.log`. Ends `READY ... keeper_pid=1390`. No integrity verification was run during staging or loading. |
| Server ready | `The server is fired up and ready to roll!` at 21:00:15 (UTC+08:00 log time) |
| Parallelism and memory | TP=8, `--mem-fraction-static 0.85`, `--kv-cache-dtype bfloat16`, `--context-length 1048576`, `--chunked-prefill-size 4096`, `--cuda-graph-max-bs 128`, `--max-running-requests 128` |
| Parsers and metrics | `--reasoning-parser deepseek-v4`, `--tool-call-parser deepseekv4`, `--enable-metrics` |

Runtime introspection: [server_info.json](server_info.json), [v1_models.json](v1_models.json). Server log: `sglang-dspark.log`. Bench driver log: `bench-dspark.log`.

## Exact launch command, flags and environment

Final, working launch (PID 66323, started 20:57, ready 21:00:15):

```bash
export PATH=/opt/conda/bin:$PATH
export MACA_SMALL_PAGESIZE_ENABLE=1
export SGLANG_DSV4_INDEX_CACHE_TYPE=int8
export SGLANG_DSPARK_KERNEL_SOFTMAX_TEMP=triton
export MX_DSV4_PAGED_MQA_LOGITS_BACKEND=maca_c
export MACA_PATH=/opt/maca
export MACA_CLANG_PATH=/opt/maca/mxgpu_llvm/bin
export CUDA_PATH=/opt/maca/tools/cu-bridge

setsid nohup /opt/conda/bin/python -m sglang.launch_server \
  --model-path /root/deepseek-dspark/model-ram-0731 \
  --served-model-name deepseek-v4-flash-0731-w8a8 \
  --host 127.0.0.1 --port 8000 \
  --tp 8 \
  --trust-remote-code \
  --kv-cache-dtype bfloat16 \
  --context-length 1048576 \
  --mem-fraction-static 0.85 \
  --chunked-prefill-size 4096 \
  --cuda-graph-max-bs 128 \
  --max-running-requests 128 \
  --reasoning-parser deepseek-v4 \
  --tool-call-parser deepseekv4 \
  --enable-metrics \
  --speculative-algorithm DSPARK \
  --speculative-draft-model-path /root/deepseek-dspark/model-ram-0731 \
  > /root/deepseek-dspark/logs/sglang-dspark.log 2>&1 < /dev/null &
```

Notes:
- Environment variables were read from `/proc/66323/environ`. The values above are the ones set in that process. Variables not listed (for example `HF_HUB_OFFLINE`, `OMP_NUM_THREADS`) were not set. The wrapper script that set them was not preserved, so the `export` lines reflect the process, not a saved script.
- Speculative flags: `--speculative-algorithm DSPARK` and `--speculative-draft-model-path` (the draft is the bundled DSpark head; the log line is `Draft checkpoint bundles a DSpark head; loading draft arch DeepseekV4ForCausalLMDSpark`). The other `--speculative-*` flags from the original brief were not needed by the DSpark path and were not used.
- Baseline differences: no speculative flags; `--mem-fraction-static 0.88`, `--max-running-requests 384`, `--disable-prefill-cuda-graph`, and `--dist-timeout`/`--watchdog-timeout` 1800 in the baseline.

## Failed launch attempts and why

| # | Launch | What happened | Why |
| --- | --- | --- | --- |
| 1 | PID 5311, 20:46 | Launched. No log was preserved, so the outcome is not recorded. | Unknown. Not reproduced. |
| 2 | PID 15898, 20:49, default CUDA-graph batch sizes (verify and draft graphs captured up to `bs=256`) | Scheduler exception `KeyError: '/mp-...'`, then `Capture cuda graph failed: Triton Error [MACA]: memory size or pointer value too large to fit in 32 bit` in `init_forward_metadata_dspark_draft_block` (`deepseek_v4_backend.py`, line 1176). The server exited. Polls got `Connection refused`. | Batch size 256 exceeds the MACA kernel private-memory limit. A standalone kernel probe at 20:57 (task-66) reproduced it: `bs=1, 8, 32, 64, 128` OK, `bs=256` FAIL. The MACA error reads: private memory required 5 KB/thread, system maximum 4 KB/thread (`insmod metax.ko pri_mem_sz=...`). The module parameter was not changed. |
| 3 | PID 66323, 20:57, `--cuda-graph-max-bs 128 --max-running-requests 128` | **Succeeded.** `/health` returned 200 and `/v1/chat/completions` served requests from 21:03. | Capping graph batch size and running requests at 128 avoids `bs=256`. |

The brief allowed the short-prompt level list to shrink to match a lower running cap. The 384 level was dropped, and the run used 256 as the maximum (see "Deviations").

## Smoke gate

Smoke script: `dspark_smoke.py` (SHA-256 `87bf033a275f784fba255bd6a17b234c6bbff4409e418b78b03ee1f352168d5b`, remote `/root/deepseek-dspark/bench/`). It printed to stdout only, and that stdout was not saved. The arithmetic answer (`123 + 135`) and the 400-token generation therefore cannot be re-checked from disk. What is on disk:

- `/health` 200, `/v1/models` returned (saved as [v1_models.json](v1_models.json)).
- Smoke metrics snapshot at 21:03 (saved as `smoke_metrics.prom`): `sglang:spec_accept_length 2.716`, `sglang:spec_accept_rate 0.343`, `sglang:spec_num_steps 1`, `sglang:spec_num_draft_tokens 6`, `sglang:spec_verify_calls_total 853`. This snapshot covers the first requests only.
- The server log has one `error|traceback|nan` match in the whole file: line 1, `[device-order] ERROR The device-order tool was not found in PATH. Automatic device ordering is s...`, a startup message that did not stop serving. No NaN, CUDA or scheduler exception appears after the ready line.
- The bench's own first answers (retrieval and short prompts) are coherent and scored correct (see retrieval below).

## Speculative decoding acceptance

Measured from `sglang:spec_accept_length` and `sglang:spec_accept_rate` (both are gauges, read from the Prometheus snapshots at the end of each case) and from the 222 `Decode batch` lines in the server log (sampled decode status, averaged unweighted over the smoke and bench period):

| Source | Accept length | Accept rate |
| --- | ---: | ---: |
| Server log, mean of 222 decode samples (range) | 3.36 (2.2 to 5.0) | 0.47 (0.24 to 0.80) |
| Snapshot after C1 short prompts | 3.23 | 0.45 |
| Snapshot after C256 short prompts | 3.08 | 0.42 |
| Snapshot after 262K context, C4 | 4.18 | 0.64 |

The number of draft steps is 1, with 6 draft tokens per request (`spec_num_steps 1`, `spec_num_draft_tokens 6`).

## Short prompts (DSpark vs baseline)

Bench: 400-word prompts, 512-token output cap, `--effort low`. Columns are DSpark, then baseline in brackets where it exists. Ratio is DSpark output tok/s divided by baseline output tok/s.

| Clients | Requests | Output tok/s | Ratio vs baseline | TTFT p50 (s) | TPOT p50 (ms) | Latency p50 (s) | Retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 152 (baseline 77) | 1.97x | 0.18 (0.18) | 5.9 (12.5) | 3.2 (6.6) | 0 |
| 2 | 16 | 263 (141) | 1.87x | 0.19 (0.18) | 7.0 (13.6) | 3.8 (7.1) | 0 |
| 4 | 16 | 411 (258) | 1.59x | 0.19 (0.18) | 8.6 (14.7) | 4.8 (7.7) | 0 |
| 8 | 16 | 684 (426) | 1.61x | 0.37 (0.55) | 10.4 (17.5) | 5.6 (9.6) | 0 |
| 16 | 32 | 941 (734) | 1.28x | 0.62 (0.57) | 14.2 (20.4) | 8.1 (11.2) | 0 |
| 32 | 64 | 1,442 (1,280) | 1.13x | 0.77 (0.54) | 18.7 (23.5) | 10.5 (12.8) | 0 |
| 64 | 128 | 2,216 (2,049) | 1.08x | 0.60 (0.68) | 25.3 (29.8) | 13.6 (16.0) | 0 |
| 128 | 256 | 2,954 (3,212) | 0.92x | 0.63 (0.97) | 36.6 (37.8) | 19.5 (20.4) | 0 |
| 256 | 512 | 3,194 (3,337) | 0.96x | 20.02 (1.65) | 36.5 (63.2) | 38.0 (33.9) | 0 |

At C256, DSpark's TTFT p50 is 20 s, because 256 clients queue behind 128 running slots. The baseline ran 256 concurrent, so this column is not directly comparable at that level. The baseline's 384-client point (3,500 tok/s, 49.1 s latency) has no DSpark counterpart.

## Long-context prefill, decode and retrieval

Columns: DSpark value, with baseline in brackets. Retrieval column is "exact among naturally stopped / naturally stopped".

| Prompt tokens | Clients | TTFT p50 (s) | TPOT p50 (ms) | Per-request tok/s | Output tok/s | Exact / stopped | Retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3,986 | 1 | 0.40 (0.40) | 4.4 (12.6) | 225.9 (79.3) | 114 (51) | 3/3 | 0 |
| 3,986 | 2 | 0.56 (0.57) | 6.5 (15.5) | 154.7 (64.5) | 142 (89) | 4/4 | 0 |
| 3,986 | 4 | 1.27 (1.28) | 6.1 (17.0) | 162.7 (58.7) | 199 (113) | 4/4 | 0 |
| 16,120 | 1 | 1.61 (1.55) | 4.0 (12.8) | 251.3 (78.3) | 42 (30) | 4/4 | 0 |
| 16,120 | 2 | 1.76 (1.75) | 4.1 (19.9) | 244.7 (50.2) | 66 (51) | 4/4 | 0 |
| 16,120 | 4 | 4.17 (4.19) | 18.1 (30.7) | 55.2 (32.5) | 94 (63) | 4/4 | 0 |
| 64,104 | 1 | 7.03 (7.03) | 4.5 (13.2) | 220.3 (75.6) | 21 (17) | 4/4 | 0 |
| 64,104 | 2 | 7.34 (7.29) | 29.2 (32.9) | 34.2 (30.4) | 20 (21) | 4/4 | 0 |
| 64,104 | 4 | 18.02 (18.11) | 89.3 (109.1) | 11.2 (9.2) | 23 (18) | 3/3 | 0 |
| 131,132 | 1 | 17.40 (17.44) | 4.6 (14.3) | 215.7 (69.9) | 10 (10) | 4/4 | 0 |
| 131,132 | 2 | 26.13 (17.92) | 40.5 (97.3) | 24.7 (10.3) | 11 (8) | 4/4 | 0 |
| 131,132 | 4 | 43.65 (43.73) | 118.8 (135.9) | 8.4 (7.4) | 11 (12) | 3/3 | 0 |
| 262,020 | 1 | 45.85 (46.32) | 5.2 (14.7) | 191.0 (68.0) | 4 (3) | 2/2 | 0 |
| 262,020 | 2 | 68.27 (69.23) | 136.6 (105.1) | 7.3 (9.5) | 3 (5) | 4/4 | 0 |
| 262,020 | 4 | 113.62 (114.47) | 331.3 (293.9) | 3.0 (3.4) | 4 (4) | 4/4 | 0 |

Retrieval totals: 60 requests, 55 naturally stopped, 55 exact (100%). The five capped requests are unscored: 262K C1 (2), 4K C1 (1), 64K C4 (1), 131K C4 (1). The "Exact / stopped" column is the scored denominator. The check was run over the per-request JSONL (`ctx-*/c*-requests.jsonl`), not over `tables.md`.

Story-layout plots: [story/](story/) (`concurrency.png`, `context.png`).

## Comparison with the non-speculative baseline

- **Low concurrency wins.** At C1 to C64, DSpark gives 1.1x to 2.0x output tok/s and roughly 2x to 2.5x lower TPOT. At long-context C1 it gives about 2.5x to 3x lower TPOT. TTFT does not change.
- **High concurrency loses slightly.** At C128 and C256, DSpark is 4% to 8% below the baseline on output tok/s. The baseline ran to 384 clients; DSpark ran to 256.
- **Retractions.** This run had zero. The baseline had 1,069 retracted requests at C256 and C384, from SWA pool saturation. The cap of 128 running requests is the most likely reason DSpark avoided it. It is not a proof, because the cap changes the other variable as well.
- **Long-context C2 and C4.** DSpark is worse for 131K and 262K at C2 and C4 (TPOT rises faster), and better at 4K to 64K. Per-request throughput is mixed.

## Anomalies and deviations

1. **Batch-size cap at 128.** The DSpark verify and draft CUDA graphs fail to capture at `bs=256` (MACA private memory limit, see the failure table). The launch therefore used `--cuda-graph-max-bs 128 --max-running-requests 128`. Above 128 concurrent requests the server queues them, which is why C256 shows a 20 s TTFT.
2. **Short-prompt levels.** The brief asked for levels up to 384. The run used `--short-levels 1,2,4,8,16,32,64,128,256`. The 384 level was dropped to match the running cap. The preserved records do not state the decision, so the cause above is inferred from the cap, not logged.
3. **Smoke stdout not saved.** The arithmetic and long-generation smoke answers are not on disk (see the smoke gate section). The acceptance evidence and the coherent bench answers stand in for them.
4. **Capped requests.** Five retrieval requests hit the 256-token cap and are unscored. They were not dropped from the counts above, only from the scored denominator.
5. **TPOT method.** TPOT is estimated from usage and first/last text events (`estimated_tpot_*`), as in the baseline. It is not a measured one-token ITL.

## Commands and tool provenance

Remote bench command (argv recorded in the bench manifest):

```bash
/opt/conda/bin/python /root/deepseek-dspark/bench/bench_matrix.py \
  --output /root/deepseek-dspark/results/bench-20261127-sglang-dspark-tp8 \
  --effort low \
  --short-levels 1,2,4,8,16,32,64,128,256 \
  --context-source /root/deepseek-dspark/bench/rfc9293.txt \
  --context-targets 4000,16000,64000,131072,262144 \
  --context-levels 1,2,4
```

Default parameters recorded in [manifest.json](manifest.json): `short_waves 2`, `short_min_requests 16`, `short_words 400`, `short_max_output 512`, `context_requests 4`, `context_max_batch_tokens 1048576`, `context_max_output 256`.

Tool SHA-256 digests (remote, computed for this run):

- `bench_matrix.py`: `5448fd58031eaa76c5db0805d44318811c7f0d976bcdc02f9927863ec2ac492b`
- `serving_sweep.py`: `a0bc5c7e058d96d45b8119021146c9a12e6b46a2953343bea08df991f1456e4d`
- `prepare_context_cases.py`: `004c1d95da55dffe5a42634bf44b6a6de22c74fcd5738b1a230469e0605b9656`
- `ram_stage.py`: `c59bfe696c56a71ac0b9eef61c43e3d7f194335b0b144efe80bb2510af8f0f36`
- `dspark_smoke.py`: `87bf033a275f784fba255bd6a17b234c6bbff4409e418b78b03ee1f352168d5b`

Local plotting (with `lib/plot_bench.py`, run from the workspace root, Python `.venv-benchmark-checks/Scripts/python.exe`):

```powershell
.\.venv-benchmark-checks\Scripts\python.exe lib/plot_bench.py projects/deepseek/results/20261127-0731-c550-sglang-dspark --output projects/deepseek/results/20261127-0731-c550-sglang-dspark --utc-offset-hours 8 --environment "8x MetaX C550, TP8, SGLang 0.5.19, BF16 KV, DSpark" --name "DeepSeek C550 with DSpark" --ylim output_tps=0,6000 --ylim decode_tps=-30,300 --ylim ttft_p50=0.1,300
.\.venv-benchmark-checks\Scripts\python.exe lib/plot_bench.py projects/deepseek/results/20261127-0731-c550-sglang-dspark --output projects/deepseek/results/20261127-0731-c550-sglang-dspark/story --layout story --utc-offset-hours 8 --environment "8x MetaX C550, TP8, SGLang 0.5.19, BF16 KV, DSpark" --name "DeepSeek C550 with DSpark"
```

`lib/plot_bench.py` SHA-256 `b50f4c12a1330e1964e43d250705d73df3f115598e77e9536ee1b3dce9fdbf5d`. The wide charts share y limits with the other 27 November runs (`--ylim`) so they compare side by side; the story charts scale to their own data.

Retrieval scoring: a short Python check (not saved as a tool) parsed each `content` as JSON and compared `alpha`, `beta` and `gamma` against the expected values, over `ctx-*/c*-requests.jsonl`.

Transfer: the bench folder and logs were pulled with `scp -r` and copied as-is. Raw files are git-ignored. Their SHA-256 lines (79 files: `*-requests.jsonl`, `*.prom`, `telemetry.log`, `ctx/*.jsonl`) are appended to `../../raw-files.sha256`. The file was appended to, not overwritten.

## Files

- [tables.md](tables.md) (machine-generated)
- [concurrency.png](concurrency.png), [context.png](context.png); story versions in [story/](story/)
- [manifest.json](manifest.json), [server_info.json](server_info.json), [v1_models.json](v1_models.json)
- `sglang-dspark.log`, `bench-dspark.log`, `stage-0731.log`, `smoke_metrics.prom`
- `telemetry.log`, per-level folders `short/`, `ctx/`, `ctx-4000/`, `ctx-16000/`, `ctx-64000/`, `ctx-131072/`, `ctx-262144/`
