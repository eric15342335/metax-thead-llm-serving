# DeepSeek-V4-Flash-0731 W8A8 on 8x MetaX C550 (SGLang 0.5.19, TP8, Non-Speculative)

27 November 2026, Asia/Singapore (UTC+08:00). Server: `ibds--3481bc7f84dc-ctdo3r7ikl` (SSH port 32629).

## Results at a glance

- **Single-client decode (C1):** **77.5 output tok/s** (79.8 per-request tok/s, TTFT p50 **0.18 s**, estimated TPOT p50 **12.5 ms**, request latency p50 **6.6 s** for 512 tokens).
- **Peak aggregate throughput:** **3,500 output tok/s** (6.84 req/s) at 384 clients, **3,337 tok/s** at 256 clients, and **3,212 tok/s** at 128 clients (zero retractions up through 128 clients).
- **Long-context decode & prefill (C1):** TTFT p50 scales from **0.40 s** at 4K to **1.55 s** at 16K, **7.03 s** at 64K, **17.44 s** at 131K, and **46.32 s** at 262K. Single-client decode TPOT remains fast across the entire range: **12.6 ms** (4K) to **14.7 ms** (262K, 68.0 per-request tok/s).
- **Exact retrieval accuracy:** **53 / 53 (100%)** of naturally stopped long-context requests across 4K–262K (C1, C2, C4) returned the exact three-key JSON values (`alpha=RIVER-8427`, `beta=CEDAR-5193`, `gamma=ORBIT-2068`). Seven of 60 requests hit the 256-token performance output cap and remain unscored.
- **Retractions & memory observations:**
  - Zero retractions across C1–C128 short prompts and all 15 long-context conditions (4K–262K × C1/C2/C4).
  - At C256 and C384 short prompts, `sglang-serve.log` (TP0) recorded **63 retraction events** totaling **1,069 retracted requests** (Prometheus `sglang:num_retracted_requests_total` on TP0 rose from 289 to 1,069 between the C256 and C384 snapshots, a delta of 780 at C384) due to the hybrid sliding-window attention (SWA) cache ratio (`swa_full_tokens_ratio=0.1` auto-selected for `DeepseekV4ForCausalLM`).
  - A separate post-matrix bonus C1 ~998K (996,687 tokens) probe hit `torch.OutOfMemoryError` in `deep_gemm/kernels/mqa/int8/maca_c_backend.py:193` (`int8_paged_mqa_logits`) requesting a 1.80 GiB temporary buffer with 868.23 MiB free at `--mem-fraction-static 0.88`. The probe's manifest and traceback are not in this folder, so this diagnosis is unverified.

## Hardware, software, and model configuration

| Item | Observed configuration |
| --- | --- |
| Host | `ibds--3481bc7f84dc-ctdo3r7ikl`, Ubuntu 22.04.3 LTS, Linux `5.15.0-119-generic`, 224 logical CPUs, 2.0 TiB RAM |
| Accelerators | 8x MetaX C550 (`MXC500`), 64 GiB HBM2e each (63.59 GiB usable) |
| MetaX stack | MACA `3.10.1.11`, KMD `3.8.30`, `mx-smi 2.3.1`, BIOS `1.33.5.0` |
| Python / runtime | Python `3.12.11` (`/opt/conda/bin/python`), `sglang 0.5.19+512ddff883.maca3.10.1.13`, `torch 2.10.0+metax3.10.1.3`, `transformers 5.16.1`, `triton 3.6.0`, `mcoplib 0.4.13` |
| Model | `DeepSeek-V4-Flash-0731` W8A8 (`compressed-tensors`), served as `deepseek-v4-flash-0731-w8a8` |
| Weight staging | RAM-first via `ram_stage.py` (PID 5340) from authorized shared store `$MODEL_STORE/deepseek-v4-flash-0731-w8a8` into `/root/deepseek-sglang/model-ram-0731` (61 files, 153.89 s, `model_file_verification: disabled`) |
| Parallelism & memory | TP=8, `--mem-fraction-static 0.88`, `--kv-cache-dtype bfloat16`, `--context-length 1048576`, `--max-running-requests 384`, `--chunked-prefill-size 4096` |
| Model memory footprint | Weight load elapsed 22.43–22.69 s per rank (TP0 22.65 s), `mem usage=35.84 GB` per GPU (`avail mem=24.88 GB` post-load); DSV4 KV calculation: `bytes_per_full_token=11976.20`, `available_bytes=17.58 GB`, `c128_state_fixed=3.78 GB`, `full_token=1,237,504` |
| Graphs & speculative decoding | Full decode CUDA graphs (`bs=[1..384]`, 44 tiers), prefill CUDA graphs disabled (`--disable-prefill-cuda-graph`), **no speculative decoding** |
| Parsers & metrics | `--reasoning-parser deepseek-v4`, `--tool-call-parser deepseekv4`, `--enable-metrics` |

Full host/GPU inventory is saved in [environment.txt](environment.txt); runtime server introspection is saved in [server-info.json](server-info.json) and [v1-models.json](v1-models.json).

## Exact launch script, CLI flags, and environment variables

Saved verbatim in [launch_sglang.sh](launch_sglang.sh):

```bash
#!/usr/bin/env bash
set -euo pipefail
export PATH="/opt/conda/bin:$PATH"
export MACA_SMALL_PAGESIZE_ENABLE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=8
exec /opt/conda/bin/python -m sglang.launch_server \
  --model-path /root/deepseek-sglang/model-ram-0731 \
  --served-model-name deepseek-v4-flash-0731-w8a8 \
  --host 127.0.0.1 \
  --port 8000 \
  --tp 8 \
  --trust-remote-code \
  --enable-metrics \
  --reasoning-parser deepseek-v4 \
  --tool-call-parser deepseekv4 \
  --kv-cache-dtype bfloat16 \
  --context-length 1048576 \
  --mem-fraction-static 0.88 \
  --max-running-requests 384 \
  --chunked-prefill-size 4096 \
  --disable-prefill-cuda-graph \
  --dist-timeout 1800 \
  --watchdog-timeout 1800
```

Launched in the background via:

```bash
setsid nohup /root/deepseek-sglang/launch_sglang.sh > /root/deepseek-sglang/logs/sglang-serve.log 2>&1 < /dev/null &
```

### Environment variable & flag notes

- `PATH="/opt/conda/bin:$PATH"`: Required so SGLang's DSV4 JIT compressor (`sglang/kernels/ops/attention/dsv4/compress.py`) finds `/opt/conda/bin/ninja` (an initial launch without `/opt/conda/bin` in `PATH` failed at JIT build with `FileNotFoundError: 'ninja'`; that log was preserved remotely as `sglang-serve-attempt1.log`).
- `MACA_SMALL_PAGESIZE_ENABLE=1`: MetaX MACA small-page allocation optimization for C550.
- `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`: Ensures offline local loading from RAM-staged weights.
- `OMP_NUM_THREADS=8`: Bounds host OpenMP thread fan-out per TP worker.
- SGLang MetaX DSV4 defaults left at package defaults (`MX_DSV4_PAGED_MQA_LOGITS_BACKEND=maca_c`, `SGLANG_DSV4_INDEX_CACHE_TYPE=int8`, `SGLANG_OPT_DSV4_NONPAGED_INDEXER=True`, `SGLANG_OPT_FLASHMLA_SPARSE_PREFILL=True`, `swa_full_tokens_ratio=0.1`).

## Smoke test and warmup

Before the benchmark matrix, `/health` returned HTTP 200 and a smoke test (`"Compute 123 + 135. Reply with just the final number."`, `temperature=0.0`, `reasoning_effort="low"`, `max_tokens=256`, saved in [smoke-test.json](smoke-test.json)) succeeded in **0.57 s**:

- `reasoning_content`: `"We need answer only final number. 123+135=258."` (15 reasoning tokens)
- `content`: `"258"` (17 total completion tokens)

A brief warmup then ran 2 short requests (160 completion tokens each, 2.12 s and 2.13 s) and 1 medium prompt (3,772 prompt tokens + 128 completion tokens, 2.38 s) so cold JIT paths did not skew steady-state timings.

## Benchmark commands and tool provenance

### Main benchmark matrix

```bash
export PATH="/opt/conda/bin:$PATH"
setsid nohup /opt/conda/bin/python -u /root/deepseek-sglang/bench/bench_matrix.py \
  --output /root/deepseek-sglang/results/bench-20261127-sglang-tp8 \
  --effort low \
  --short-levels 1,2,4,8,16,32,64,128,256,384 \
  --context-source /root/deepseek-sglang/bench/rfc9293.txt \
  --context-targets 4000,16000,64000,131072,262144 \
  --context-levels 1,2,4 \
  > /root/deepseek-sglang/logs/bench-matrix.log 2>&1 < /dev/null &
```

Default `bench_matrix.py` parameters recorded in [manifest.json](manifest.json): `--short-waves 2`, `--short-min-requests 16`, `--short-words 400`, `--short-max-output 512`, `--context-requests 4`, `--context-max-batch-tokens 1048576`, `--context-max-output 256`.

Tool SHA-256 digests (from [manifest.json](manifest.json)):
- `bench_matrix.py`: `5448fd58031eaa76c5db0805d44318811c7f0d976bcdc02f9927863ec2ac492b`
- `serving_sweep.py`: `a0bc5c7e058d96d45b8119021146c9a12e6b46a2953343bea08df991f1456e4d`
- `prepare_context_cases.py`: `004c1d95da55dffe5a42634bf44b6a6de22c74fcd5738b1a230469e0605b9656`

### Visualization commands

```powershell
.\.venv-benchmark-checks\Scripts\python.exe lib/plot_bench.py projects/deepseek/results/20261127-0731-c550-sglang --output projects/deepseek/results/20261127-0731-c550-sglang --utc-offset-hours 8 --environment "8x MetaX C550, TP8, SGLang 0.5.19, BF16 KV, no spec" --name "DeepSeek C550, no speculative decoding" --ylim output_tps=0,6000 --ylim decode_tps=-30,300 --ylim ttft_p50=0.1,300
.\.venv-benchmark-checks\Scripts\python.exe lib/plot_bench.py projects/deepseek/results/20261127-0731-c550-sglang --output projects/deepseek/results/20261127-0731-c550-sglang/story --layout story --utc-offset-hours 8 --environment "8x MetaX C550, TP8, SGLang 0.5.19, BF16 KV, no spec" --name "DeepSeek C550, no speculative decoding"
```

`lib/plot_bench.py` SHA-256 `b50f4c12a1330e1964e43d250705d73df3f115598e77e9536ee1b3dce9fdbf5d`. The wide charts share y limits with the other 27 November runs (`--ylim`) so they compare side by side; the story charts scale to their own data.

## Short-prompt concurrency sweep

![Short-prompt concurrency sweep](concurrency.png)

Every short request (1,824 total) ended at the 512-token output cap, and only 70 of them contain answer text. Throughput and TTFT count reasoning tokens, and TTFT is time to the first generated text, reasoning included.

| Clients | Requests | Output tok/s | Req/s | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | Per-request tok/s | TPOT p95 (ms) | Latency p50 (s) | Retractions (Prom) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 77 | 0.15 | 0.18 | 0.21 | 12.5 | 79.8 | 12.6 | 6.6 | 0 |
| 2 | 16 | 141 | 0.28 | 0.18 | 0.77 | 13.6 | 73.7 | 13.8 | 7.1 | 0 |
| 4 | 16 | 258 | 0.50 | 0.18 | 1.04 | 14.7 | 67.8 | 15.0 | 7.7 | 0 |
| 8 | 16 | 426 | 0.83 | 0.55 | 1.12 | 17.5 | 57.1 | 17.6 | 9.6 | 0 |
| 16 | 32 | 734 | 1.43 | 0.57 | 1.14 | 20.4 | 49.1 | 20.5 | 11.2 | 0 |
| 32 | 64 | 1,280 | 2.50 | 0.54 | 1.08 | 23.5 | 42.6 | 24.2 | 12.8 | 0 |
| 64 | 128 | 2,049 | 4.00 | 0.68 | 1.17 | 29.8 | 33.5 | 30.4 | 16.0 | 0 |
| 128 | 256 | 3,212 | 6.27 | 0.97 | 1.79 | 37.8 | 26.4 | 39.3 | 20.4 | 0 |
| 256 | 512 | 3,337 | 6.52 | 1.65 | 2.80 | 63.2 | 15.8 | 69.7 | 33.9 | 289 |
| 384 | 768 | 3,500 | 6.84 | 3.29 | 15.56 | 84.9 | 11.8 | 122.1 | 49.1 | 780 |

## Long-context prefill, decode, and retrieval

![Long-context benchmark matrix](context.png)

| Prompt tokens | Clients | Requests | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | Per-request tok/s | Output tok/s | Exact / Natural | Retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3,986 | 1 | 4 | 0.40 | 0.72 | 12.6 | 79.3 | 51 | 4/4 | 0 |
| 3,986 | 2 | 4 | 0.57 | 0.75 | 15.5 | 64.5 | 89 | 4/4 | 0 |
| 3,986 | 4 | 4 | 1.28 | 1.47 | 17.0 | 58.7 | 113 | 4/4 | 0 |
| 16,120 | 1 | 4 | 1.55 | 4.12 | 12.8 | 78.3 | 30 | 4/4 | 0 |
| 16,120 | 2 | 4 | 1.75 | 2.88 | 19.9 | 50.2 | 51 | 4/4 | 0 |
| 16,120 | 4 | 4 | 4.19 | 5.86 | 30.7 | 32.5 | 63 | 4/4 | 0 |
| 64,104 | 1 | 4 | 7.03 | 7.80 | 13.2 | 75.6 | 17 | 4/4 | 0 |
| 64,104 | 2 | 4 | 7.29 | 12.99 | 32.9 | 30.4 | 21 | 3/3 | 0 |
| 64,104 | 4 | 4 | 18.11 | 27.02 | 109.1 | 9.2 | 18 | 4/4 | 0 |
| 131,132 | 1 | 4 | 17.44 | 18.50 | 14.3 | 69.9 | 10 | 3/3 | 0 |
| 131,132 | 2 | 4 | 17.92 | 32.05 | 97.3 | 10.3 | 8 | 3/3 | 0 |
| 131,132 | 4 | 4 | 43.73 | 66.23 | 135.9 | 7.4 | 12 | 3/3 | 0 |
| 262,020 | 1 | 4 | 46.32 | 48.27 | 14.7 | 68.0 | 3 | 4/4 | 0 |
| 262,020 | 2 | 4 | 69.23 | 92.61 | 105.1 | 9.5 | 5 | 2/2 | 0 |
| 262,020 | 4 | 4 | 114.47 | 175.34 | 293.9 | 3.4 | 4 | 3/3 | 0 |

Story-layout plots are also generated under [story/](story/). Full machine-generated tables are in [tables.md](tables.md).

## Anomalies and tuning observations

1. **C256/C384 SWA pool retractions:** SGLang 0.5.19 auto-sets `swa_full_tokens_ratio=0.1` for `DeepseekV4ForCausalLM`, leaving ~123K SWA slots against 1,237,504 full-attention tokens. At 256–384 concurrent 512-token requests, the SWA pool saturates, causing 63 TP0 retraction events (1,069 total retracted requests across C256 and C384 between 20:41:33 and 20:44:10 UTC). Throughput still scaled to 3,500 tok/s, while C128 achieved 3,212 tok/s with zero retractions and 37.8 ms TPOT. For production serving without retractions on 8x C550 with BF16 KV, capping `--max-running-requests` around 192–224 (or increasing `--swa-full-tokens-ratio` if workload is short-prompt heavy) should avoid retractions. This is untested: the sweep goes from C128 (zero retractions) straight to C256, and no run at C192 or C224 was made.
2. **Bonus 998K (996,687-token) C1 probe OOM:** After the main matrix completed and was pulled, a separate C1 probe (`--context-targets 998000 --context-levels 1 --context-requests 1 --context-max-output 512` to `/root/deepseek-sglang/results/bench-20261127-sglang-tp8-1m`) triggered `torch.OutOfMemoryError` on GPU 7 inside `deep_gemm/kernels/mqa/int8/maca_c_backend.py:193` (`int8_paged_mqa_logits`), which requested 1.80 GiB temporary workspace when 868.23 MiB remained free under `--mem-fraction-static 0.88`. Running near-1M prompts with BF16 KV on 64 GiB C550 may need more scratch headroom. Candidate mitigations (`--mem-fraction-static 0.84` or `PYTORCH_ALLOC_CONF=expandable_segments:True`) were not tested. The saved server log ends mid-prefill with 681,310 pending tokens and does not contain the OOM traceback.
3. **Default Triton MoE config warning:** Startup logs note missing tuned Triton MoE configs for `Device_4000,dtype=int8_w8a8,per_channel_quant=True`; SGLang fell back to default MoE configs cleanly.

## Evidence and raw file digests

All 81 git-ignored raw evidence files (`*-requests.jsonl`, `*.prom`, `telemetry.log`, `ctx/*.jsonl`) under `results/20261127-0731-c550-sglang/` have their SHA-256 digests appended to `../../raw-files.sha256`.
