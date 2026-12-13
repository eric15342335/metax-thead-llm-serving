# Qwen3.8-Flash-Next benchmark, 27 November 2026 (4× PPU-ZW810, TP=4, non-speculative)

Complete non-speculative benchmark of Qwen3.8-Flash-Next W8A8 on 4× Alibaba PPU-ZW810 (96 GiB) with vLLM 0.31.1 (the `vllm-sail` plugin is 0.1.dev1; the plot environment label "vllm-sail 0.31.1" means vLLM 0.31.1):
- All 4 acceptance smoke test cases (`image`, `text`, `thinking`, `tool_call`) passed.
- Full short-prompt concurrency sweep (C1–C256, 9 levels) completed with 0 preemptions.
- Full 15-case long-context matrix (4K, 16K, 64K, 131K, 250K × C1, C2, C4) completed with 60/60 retrieval answers containing the expected values (substring scoring; see Key Findings for the strict-format count) and 0 preemptions.

## Setup & Exact Reproducibility

| | |
| --- | --- |
| Server | 4 × Alibaba PPU-ZW810 (96 GiB, 98,304 MiB each), Ubuntu 24.04, SSH port 31092 (`ibqp--9915665b2b97-6pqv2ftmb7`) |
| Runtime | `/opt/qwen38-vllm-20261022/venv/bin/vllm`: `vllm 0.31.1.dev0+gdb9527a46.d20261022.empty`, `vllm-sail 0.1.dev1+gbab03b443.d20261022`, `torch 2.13.0+v0.1.0.ppu2.2.0` |
| Checkpoint | `<shared-store>/<another-user>/Qwen3.8-Flash-Next-MoE-Quant-W-INT8-PerChannel-A-INT8-PerToken` (INT8 per-channel weights, INT8 per-token dynamic activations, BF16 vision tower and gates) |
| RAM staging | `python3 /root/qwen38/scripts/ram_stage.py /root/qwen38/model-ram-<colleague>-20261127 --source <checkpoint>` (keeper PID `3240`, staged in 162.9 s with `model_file_verification: "disabled"`, kept alive for the entire run) |
| Model footprint | 56.08 GiB weights per PPU (loaded from RAM in 35.2–35.5 s); 27.15 GiB available KV cache per PPU; BF16 KV cache capacity: **2,170,308 tokens** (8.28× max concurrency at 262,144 tokens/req) |
| Client | `/root/qwen38/bench/bench_matrix.py` over loopback (`http://127.0.0.1:8000`). Arguments and tool SHA-256 are recorded in [manifest.json](manifest.json) |
| Tool SHA-256 | `bench_matrix.py` `5448fd58…`, `serving_sweep.py` `a0bc5c7e…`, `prepare_context_cases.py` `004c1d95…` |
| Mode | Non-thinking by default (`{"enable_thinking": false}`), non-speculative (no MTP/draft model), graph mode (capture log: `PIECEWISE` breakable CUDA graphs; the engine config string reads `FULL_AND_PIECEWISE`), prefix caching enabled |

### Exact Environment Variables

Loaded from `/opt/qwen38-vllm-20261022/isolated-env.json`:
```bash
export PPU_SDK=/opt/qwen38-vllm-20261022/native-sdk/PPU_SDK
export PPU_PATH=/opt/qwen38-vllm-20261022/native-sdk/PPU_SDK
export PPU_HOME=/opt/qwen38-vllm-20261022/native-sdk/PPU_SDK
export PCCL_PATH=/opt/qwen38-vllm-20261022/native-sdk/pccl
export HGCC=/opt/qwen38-vllm-20261022/native-sdk/PPU_SDK/bin/hgcc
export PYTORCH_SAIL_ARCH=ppu_10
export VLLM_TARGET_DEVICE=empty
export PATH=/opt/qwen38-vllm-20261022/native-sdk/PPU_SDK/bin:/opt/qwen38-vllm-20261022/venv/bin:/usr/local/PPU_SDK/CUDA_SDK/bin:/usr/local/PPU_SDK/bin:/usr/local/PPU_SDK/asight/bin:/usr/local/PPU_SDK/ppu-smi/bin:/usr/local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export LD_LIBRARY_PATH=/opt/qwen38-vllm-20261022/native-sdk/pccl/lib:/opt/qwen38-vllm-20261022/native-sdk/PPU_SDK/lib:/usr/local/PPU_SDK/CUDA_SDK/lib64:/usr/local/PPU_SDK/lib:/usr/local/lib:/usr/local/PPU_SDK/CUDA_SDK/lib64:/usr/local/PPU_SDK/lib:
```

Additional exports set in `/root/qwen38/scripts/serve.sh` (identical to [../../server/serve.sh](../../../../serve/ppu-zw810/qwen3.8-flash-next/serve.sh)):
```bash
export VLLM_PLUGINS=ppu
export VLLM_USE_DEEP_GEMM=1
export VLLM_SAIL_DENSE_BACKEND=deepgemm
export VLLM_SAIL_MOE_BACKEND=deepgemm
export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_SAIL_USE_PLA=0
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
```

### Exact Launch, Smoke, Benchmark & Plot Commands

1. **Server launch** (started at 04:25 UTC+8, healthy at 04:51 UTC+8 after cold Triton/DeepGEMM/CUDA-graph compilation):
   ```bash
   setsid nohup /root/qwen38/scripts/serve.sh /root/qwen38/model-ram-<colleague>-20261127 \
     > /root/qwen38/logs/serve-20261127.log 2>&1 < /dev/null &
   ```
   Expanded `vllm serve` command executed by `serve.sh`:
   ```bash
   /opt/qwen38-vllm-20261022/venv/bin/vllm serve /root/qwen38/model-ram-<colleague>-20261127 \
     --served-model-name Qwen3.8-Flash-Next --host 127.0.0.1 --port 8000 \
     --tensor-parallel-size 4 --trust-remote-code --max-model-len auto \
     --enable-prefix-caching --max-num-seqs 256 --gpu-memory-utilization 0.90 \
     --mm-encoder-attn-backend TRITON_ATTN \
     --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_xml \
     --default-chat-template-kwargs '{"enable_thinking": false}' \
     --engram-config '{"cpu_offload": false, "dp_shared_memory": false}'
   ```

2. **Acceptance smoke test**:
   ```bash
   /opt/qwen38-vllm-20261022/venv/bin/python -I /root/qwen38/scripts/smoke.py /root/qwen38/logs/smoke-20261127
   ```

3. **Benchmark matrix** (note: launched without `-I` so `/root/qwen38/bench/serving_sweep.py` is importable from the script directory; elapsed 761 s):
   ```bash
   cd /root/qwen38/bench
   setsid nohup /opt/qwen38-vllm-20261022/venv/bin/python bench_matrix.py \
     --output /root/qwen38/results/bench-20261127-ppu-tp4 \
     --short-levels 1,2,4,8,16,32,64,128,256 \
     --context-source /root/qwen38/bench/rfc9293.txt \
     --context-targets 4000,16000,64000,131072,250000 \
     --context-levels 1,2,4 \
     > /root/qwen38/logs/bench-20261127.log 2>&1 < /dev/null &
   ```

4. **Local visualization**:
   ```powershell
   .\.venv-benchmark-checks\Scripts\python.exe lib/plot_bench.py projects/qwen38/results/bench-20261127-ppu-tp4 --output projects/qwen38/results/bench-20261127-ppu-tp4 --utc-offset-hours 8 --environment "4x PPU-ZW810, TP4, vLLM 0.31.1 (vllm-sail 0.1.dev1), W8A8/BF16 KV, no spec" --name "Qwen PPU, no speculative decoding" --ylim output_tps=0,6000 --ylim decode_tps=-30,300 --ylim ttft_p50=0.1,300
   .\.venv-benchmark-checks\Scripts\python.exe lib/plot_bench.py projects/qwen38/results/bench-20261127-ppu-tp4 --output projects/qwen38/results/bench-20261127-ppu-tp4/story --layout story --utc-offset-hours 8 --environment "4x PPU-ZW810, TP4, vLLM 0.31.1 (vllm-sail 0.1.dev1), W8A8/BF16 KV, no spec" --name "Qwen PPU, no speculative decoding"
   ```

   `lib/plot_bench.py` SHA-256 `b50f4c12a1330e1964e43d250705d73df3f115598e77e9536ee1b3dce9fdbf5d`. The wide charts share y limits with the other 27 November runs (`--ylim`) so they compare side by side; the story charts scale to their own data.

## Acceptance Smoke Test

All 4 cases in [smoke-20261127](smoke-20261127) passed (`ALL PASS`):

| Case | Latency | Output tokens | Reasoning chars | Output / Tool Call | Status |
| --- | ---: | ---: | ---: | --- | --- |
| `image` | 7.0 s | 8 | 0 | `red=3, blue=1` | PASS |
| `text` | 0.1 s | 4 | 0 | `410` | PASS |
| `thinking` | 0.8 s | 83 | 168 | `410` | PASS |
| `tool_call` | 0.4 s | 39 | 0 | `add_integers({"a": 17, "b": 19})` | PASS |

## Short Prompts

Short prompts are ~40 input tokens with up to 512 output tokens, in 2 waves (at least 16 requests per level).

![Concurrency sweep](concurrency.png)

| Clients | Requests | Output tok/s | Req/s | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | Per-stream tok/s | Latency p50 (s) | Preemptions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 108 | 0.21 | 0.07 | 0.53 | 8.9 | 112.8 | 4.6 | 0 |
| 2 | 16 | 152 | 0.30 | 0.09 | 1.21 | 11.8 | 85.1 | 6.1 | 0 |
| 4 | 16 | 293 | 0.58 | 0.09 | 0.82 | 13.0 | 76.6 | 6.8 | 0 |
| 8 | 16 | 534 | 1.05 | 0.16 | 0.21 | 14.6 | 68.4 | 7.6 | 0 |
| 16 | 32 | 807 | 1.59 | 0.25 | 2.12 | 17.4 | 57.5 | 9.8 | 0 |
| 32 | 64 | 1,395 | 2.74 | 0.46 | 0.59 | 22.0 | 45.5 | 11.6 | 0 |
| 64 | 128 | 2,214 | 4.34 | 0.46 | 0.91 | 27.9 | 35.9 | 14.7 | 0 |
| 128 | 256 | 3,790 | 7.45 | 1.26 | 1.56 | 31.2 | 32.1 | 17.1 | 0 |
| 256 | 512 | 4,893 | 9.65 | 0.90 | 3.00 | 48.9 | 20.5 | 25.8 | 0 |

There were 0 preemptions across all 9 concurrency levels. Aggregate output throughput scaled monotonically from 108 tok/s at C1 (112.8 tok/s per stream) to **4,893 tok/s** at C256 (20.5 tok/s per stream, capped by `--max-num-seqs 256`).

## Long Context

Long prompts come from RFC 9293 text with a retrieval question (4 requests per case, max 256 output tokens). Total prefix-cache hit rate across all 15 long-context cases was **0.90%** (50,176 of 5,573,400 prompt tokens: 1.20% at 131K C1/C2/C4, 2.52% at 250K C1, 0.63% at 250K C2, and 0% elsewhere), confirming that prefill timings reflect real computation.

![Long context](context.png)

| Prompt tokens | Clients | Prefill (input tok/s) | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | Per-stream tok/s | Retrieval correct | Preemptions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,047 | 1 | 3,705 | 0.47 | 0.57 | 13.0 | 76.7 | 4/4 | 0 |
| 4,047 | 2 | 4,542 | 0.69 | 0.92 | 23.4 | 42.7 | 4/4 | 0 |
| 4,047 | 4 | 4,598 | 2.39 | 2.44 | 22.3 | 44.8 | 4/4 | 0 |
| 16,104 | 1 | 9,308 | 1.12 | 1.16 | 12.0 | 83.2 | 4/4 | 0 |
| 16,104 | 2 | 9,444 | 1.95 | 2.47 | 28.3 | 35.3 | 4/4 | 0 |
| 16,104 | 4 | 12,156 | 3.24 | 4.13 | 39.3 | 25.4 | 4/4 | 0 |
| 63,918 | 1 | 12,709 | 4.48 | 4.48 | 11.9 | 84.0 | 4/4 | 0 |
| 63,918 | 2 | 13,622 | 6.69 | 8.64 | 57.9 | 17.3 | 4/4 | 0 |
| 63,918 | 4 | 14,913 | 10.99 | 15.76 | 131.8 | 7.6 | 4/4 | 0 |
| 131,020 | 1 | 13,932 | 8.93 | 9.02 | 9.5 | 105.3 | 4/4 | 0 |
| 131,020 | 2 | 14,627 | 13.17 | 17.26 | 102.2 | 9.8 | 4/4 | 0 |
| 131,020 | 4 | 15,111 | 21.90 | 32.73 | 274.2 | 3.6 | 4/4 | 0 |
| 249,361 | 1 | 12,829 | 19.04 | 19.06 | 8.1 | 124.1 | 4/4 | 0 |
| 249,361 | 2 | 13,149 | 28.50 | 37.48 | 206.0 | 4.9 | 4/4 | 0 |
| 249,361 | 4 | 13,256 | 47.68 | 72.00 | 471.3 | 2.1 | 4/4 | 0 |

### Key Findings

- **Retrieval**: 60/60 long-context answers contain all three expected values across all 15 cases, including 250K C1, C2, and C4 (`lib/plot_bench.py` substring scoring). Only 47/60 are bare JSON as the prompt asked; 13 are wrapped in Markdown fences.
- **Flat single-stream decode up to 250K**: At C1, decode TPOT stays at 8.1–13.0 ms/tok across every prompt length (124.1 tok/s at 250K), reflecting the hybrid linear-attention architecture.
- **End-to-end input throughput, not a prefill ceiling**: The "Prefill" column is prompt tokens divided by the whole batch's elapsed time, which includes decode (`lib/serving_sweep.py`, `input_tokens_per_second`). It tops out at ~13–15K input tok/s (peak 15,111 at 131K C4; 13,256 at 250K C4).
- **Higher TPOT at C2/C4**: TPOT p50 rises at C2/C4 (e.g. 206.0 ms and 471.3 ms at 250K). This is consistent with concurrent long-prompt prefills stalling decode steps under the shared scheduler, but this run does not isolate that cause.
- **KV-cache usage**: 0 preemptions across the entire run, but sampled KV-cache usage reached 53.95% (`vllm:kv_cache_usage_perc` in `telemetry.log`), so pressure was not zero. 250K × 4 (~1.0M tokens) fits inside the 2.17M-token BF16 KV cache.

## Device Telemetry (`ppu-smi`, 76 samples every ~10 s)

| PPU | Memory used, min–max (MiB of 98,304) | Mean (MiB) | PPU util mean | Memory util mean | Power mean / max (W) | Temp max (°C) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 88,007–89,425 | 88,931 | 91% | 90% | 236 / 278 | 48 |
| 1 | 88,007–89,425 | 88,930 | 94% | 90% | 227 / 268 | 39 |
| 2 | 88,007–89,425 | 88,929 | 93% | 90% | 226 / 270 | 48 |
| 3 | 88,007–89,425 | 88,929 | 93% | 90% | 221 / 262 | 40 |

All 4 PPUs sustained 91–94% average utilization, 221–236 W average power (278 W peak), and <=48 °C peak temperature throughout the 12.7-minute benchmark.

## Files

- Charts & tables: [tables.md](tables.md), [concurrency.png](concurrency.png), [context.png](context.png), and story-layout charts under [story/](story/).
- Run metadata & logs: [manifest.json](manifest.json), [serve-20261127.log](serve-20261127.log), [bench-20261127.log](bench-20261127.log), and [smoke-20261127/](smoke-20261127/).
- Raw per-request JSONL, Prometheus snapshots, generated context prompts, and `telemetry.log` remain on disk (git-ignored) with all 78 SHA-256 digests appended to `../../raw-files.sha256`.
