# GLM-5.3-Flash W8A8 Non-Speculative SGLang 0.5.19 Benchmark (8× MetaX C550, TP=8)

Date: 27 November 2026 (UTC+8; server timestamps UTC `2026-11-26 20:25–21:10`).  
Host: `ibg--3ca7e0eba691-kc4ylbwjuy` (`root@<ssh-host>`, SSH port `30466`).

## 1. Environment & Software Stack

- **Hardware:** 8× MetaX C550 (64 GiB HBM/card, 512 GiB aggregate HBM), 2.0 TiB host RAM, full-mesh MetaXLink.
- **Driver / SDK:** Host KMD `3.8.30`, container MACA SDK `3.10.1.11`, `mx-smi 2.3.1`.
- **Engine:** `sglang 0.5.19+512ddff883.maca3.10.1.13` (`/opt/conda/bin/python`, Python 3.12), `torch 2.10.0+metax3.10.1.3`, `mcoplib 0.4.13` (built against MACA `3.9.0.31`; torch and MACA minimum checks passed, but the startup log warns of a release 3.9 build versus a 3.10 runtime).
- **Model Checkpoint:** `glm-5.3-flash-w8a8-int8` (`Glm5NextForConditionalGeneration`, `compressed-tensors` W8A8-INT8, 62 safetensors shards, `max_model_len=1,048,576`), staged from `$MODEL_STORE/glm-5.3-flash-w8a8-int8` into `/root/glm-sglang/model-ram-glm53`.
- **Speculative Decoding:** **Disabled** (pure non-speculative target serving).

## 2. Exact Commands, Environment Variables & Tool Provenance

### 2.1 RAM-First Staging (Keeper Kept Alive Throughout Run)

```bash
python3 /root/glm-sglang/bench/ram_stage.py /root/glm-sglang/model-ram-glm53 \
  --source $MODEL_STORE/glm-5.3-flash-w8a8-int8
```

- Keeper PID `3711` remained alive for the entire run; `RAM_STAGE_READY.json` completed in **159.80 s** with `"model_file_verification": "disabled"`. The READY file and the launch-environment capture are not in this folder, so these values are not verified from it.

### 2.2 SGLang 0.5.19 Launch Command (PID `168918`)

```bash
setsid nohup env \
  PATH="/opt/conda/bin:$PATH" \
  MX_ENABLE_KDA_PROJECTION_FUSION=0 \
  MACA_SMALL_PAGESIZE_ENABLE=1 \
  /opt/conda/bin/python -m sglang.launch_server \
  --model-path /root/glm-sglang/model-ram-glm53 \
  --served-model-name glm-5.3-flash-w8a8 \
  --host 127.0.0.1 \
  --port 8000 \
  --tp 8 \
  --trust-remote-code \
  --enable-metrics \
  --reasoning-parser glm45 \
  --tool-call-parser glm47 \
  --kv-cache-dtype bfloat16 \
  --mem-fraction-static 0.85 \
  --max-running-requests 256 \
  --max-mamba-cache-size 264 \
  --disable-radix-cache \
  --chunked-prefill-size 4096 \
  --disable-prefill-cuda-graph \
  --dsa-decode-backend tilelang \
  --dsa-prefill-backend tilelang \
  > /root/glm-sglang/logs/sglang-serve.log 2>&1 < /dev/null &
```

#### Rationale for Every Environment Variable & Non-Default CLI Flag

| Setting | Value | Reason |
| --- | --- | --- |
| `PATH` | `"/opt/conda/bin:$PATH"` | Non-interactive SSH shells omit `/opt/conda/bin`; required so JIT compilation finds `/opt/conda/bin/ninja` (attempt 1 failed with `FileNotFoundError: 'ninja'`). |
| `MX_ENABLE_KDA_PROJECTION_FUSION` | `0` | Safety default per `projects/metax-runtime/tarball-audit.md` and `sglang/srt/environ.py:L727`. |
| `MACA_SMALL_PAGESIZE_ENABLE` | `1` | Standard MetaX C550 HBM allocation efficiency setting. |
| `--kv-cache-dtype` | `bfloat16` | Matched BF16 KV control across C550 benchmarks. |
| `--mem-fraction-static` | `0.85` | Safe near-256K prefill headroom on 64 GiB C550 (`projects/glm/evidence/20261124-c550-prefill-memory/`). |
| `--disable-radix-cache` | *(flag)* | With radix cache enabled, SGLang reserves 5 Mamba state slots per request (`kv_cache_configurator.py:L2161`), capping `max_running_requests` to 71. Disabling radix cache reduces Mamba slots to 1 per request (matching our cold-prefix benchmark where every prompt starts with a unique line) and preserves full FP32 SSM state precision. |
| `--max-mamba-cache-size` | `264` | Allocates 264 FP32 Mamba slots (`conv_state` 0.15 GiB + `ssm_state` 4.40 GiB = 4.55 GiB/GPU), unlocking full `--max-running-requests 256` while expanding BF16 KV cache from 582,848 tokens (6.90 GiB) to **720,704 tokens** (8.54 GiB/GPU). |
| `--chunked-prefill-size` | `4096` | Bounded activation memory for long-context prefill up to 250K tokens. |
| `--disable-prefill-cuda-graph` | *(flag)* | Full decode CUDA graphs enabled (`bs=[1..256]`, 36 batch sizes), prefill eager. |
| `--dsa-decode-backend` / `--dsa-prefill-backend` | `tilelang` / `tilelang` | GLM-5.3-Flash uses `index_kpool > 1`, which raises `NotImplementedError` under default backends in `dsa_backend.py:L1013` unless both decode and prefill use `tilelang` (attempts 2–3). |
| `--reasoning-parser` / `--tool-call-parser` | `glm45` / `glm47` | Supported GLM-5.3 reasoning and tool-call parsers in `sglang 0.5.19`. |

#### Verified Server Allocation (`/get_server_info` & `sglang-serve.log`)

- Weight load from RAM: **24.76–25.02 s** per rank (TP0 24.77 s), **38.27 GiB/GPU** (`avail mem=22.44 GiB`).
- Mamba cache: `max_mamba_cache_size=264` (`conv_state=0.15 GiB`, `ssm_state=4.40 GiB`).
- KV cache: `dtype=torch.bfloat16`, **`max_total_num_tokens=720,704`** (`8.54 GiB/GPU`), post-pool `avail mem=8.19 GiB`.
- Decode CUDA graphs: `backend=full`, `bs=[1, 2, 4, 8, 12, 16, 24, ..., 256]`.
- Raw endpoint snapshots saved alongside this report: [`server-info.json`](server-info.json), [`v1-models.json`](v1-models.json), and `sglang-serve.log`.

### 2.3 Smoke Test & Warmup Wave

1. **Smoke test** (`/v1/chat/completions`, `What is 123 + 135? Reply with just the number.`, `max_tokens=128`, `temperature=0.0`, `chat_template_kwargs={"reasoning_effort": "low"}`): returned `'258'` in **0.64 s** (`prompt_tokens=26`, `completion_tokens=4`, `reasoning_tokens=1`).
2. **Warmup wave** (pre-compiling runtime Triton/TileLang kernels prior to timed runs):
   - 4 concurrent short requests (`max_tokens=96`): completed in **1.94–1.96 s** (`43–45` completion tokens each).
   - 1 chunked-prefill request (`4,424` prompt tokens, `max_tokens=64`): completed in **80.32 s** (absorbing cold chunked-prefill Triton kernel compilation).

### 2.4 Benchmark Command & Tool SHA-256

```bash
setsid nohup /opt/conda/bin/python -u /root/glm-sglang/bench/bench_matrix.py \
  --output /root/glm-sglang/results/bench-20261127-sglang-tp8 \
  --effort low \
  --short-levels 1,2,4,8,16,32,64,128,256 \
  --context-source /root/glm-sglang/bench/rfc9293.txt \
  --context-targets 4000,16000,64000,131072,250000 \
  --context-levels 1,2,4 \
  --context-max-batch-tokens 600000 \
  > /root/glm-sglang/logs/bench-20261127-sglang-tp8.log 2>&1 < /dev/null &
```

- `--context-max-batch-tokens 600000` matches the 720,704-token BF16 KV pool: it runs `131072 × C4` (524,288 prompt tokens) and `250000 × C2` (500,000 prompt tokens) cleanly while skipping `250000 × C4` (1,000,000 prompt tokens > 720,704 pool capacity).

| File | SHA-256 |
| --- | --- |
| `bench_matrix.py` | `5448fd58031eaa76c5db0805d44318811c7f0d976bcdc02f9927863ec2ac492b` |
| `prepare_context_cases.py` | `004c1d95da55dffe5a42634bf44b6a6de22c74fcd5738b1a230469e0605b9656` |
| `ram_stage.py` | `c59bfe696c56a71ac0b9eef61c43e3d7f194335b0b144efe80bb2510af8f0f36` |
| `serving_sweep.py` | `a0bc5c7e058d96d45b8119021146c9a12e6b46a2953343bea08df991f1456e4d` |
| `rfc9293.txt` | `6d9ac8be4b0286f8c3d337addf442b2eb6a9b14e1366594ea7fbc273f93dc2d9` |

## 3. Short-Prompt Concurrency Sweep (`C1–C256`, `effort=low`, `max_output=512`)

1,048 of 1,056 requests hit the 512-token output cap. Eight stopped naturally: one at C64, two at C128, and five at C256 (per-level `stopped_naturally` in the summaries). Retractions/preemptions are reported as 0 at all 9 levels, based on SGLang gauge snapshots taken before and after each level; intermediate samples were not recorded, so this does not rule out events between snapshots.

| Concurrency | Requests | Output tok/s | Total tok/s | TTFT p50 (ms) | TTFT p95 (ms) | Est. TPOT p50 (ms) | Latency p50 (s) | Retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 57.69 | 61.56 | 186.4 | 242.8 | 16.94 | 8.86 | 0 |
| 2 | 16 | 104.70 | 111.72 | 188.4 | 827.4 | 18.53 | 9.66 | 0 |
| 4 | 16 | 188.01 | 200.63 | 378.1 | 627.3 | 20.55 | 10.88 | 0 |
| 8 | 16 | 342.05 | 365.01 | 388.4 | 772.1 | 22.59 | 11.97 | 0 |
| 16 | 32 | 554.55 | 591.78 | 473.6 | 787.1 | 27.86 | 14.77 | 0 |
| 32 | 64 | 916.96 | 978.52 | 637.2 | 853.0 | 33.70 | 17.86 | 0 |
| 64 | 128 | 1,443.92 | 1,541.29 | 743.6 | 1,232.0 | 42.22 | 22.33 | 0 |
| 128 | 256 | 2,077.35 | 2,217.31 | 1,020.6 | 1,087.1 | 59.80 | 31.49 | 0 |
| **256** | **512** | **2,887.11** | **3,083.84** | **1,537.5** | **1,766.1** | **85.78** | **45.31** | **0** |

![Short-prompt concurrency scaling](concurrency.png)

## 4. Long-Context Matrix (`4K–250K`, RFC 9293 Needle Retrieval, Cold Prefix)

All 56 long-context requests completed naturally (`stopped_naturally=4/4` per cell) with **0 retractions/preemptions** and **0 OOMs**. `ctx-250000 C4` was skipped by `--context-max-batch-tokens 600000` because 1,000,000 concurrent prompt tokens exceeds the 720,704-token BF16 KV cache pool.

| Target | Conc. | Avg Prompt Tokens | Input tok/s | TTFT p50 (s) | TTFT p95 (s) | Est. TPOT p50 (ms) | Strict JSON | Exact Values | Retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| 4,000 | 1 | 4,106 | 1,805.3 | 0.74 | 3.83 | 18.38 | 4/4 | 4/4 | 0 |
| 4,000 | 2 | 4,106 | 1,395.5 | 4.90 | 8.58 | 19.49 | 4/4 | 4/4 | 0 |
| 4,000 | 4 | 4,106 | 5,635.2 | 2.22 | 2.22 | 20.11 | 4/4 | 4/4 | 0 |
| 16,000 | 1 | 16,080 | 4,004.8 | 2.23 | 5.23 | 18.69 | 0/4* | 4/4 | 0 |
| 16,000 | 2 | 16,080 | 4,629.6 | 6.17 | 8.06 | 20.04 | 3/4* | 4/4 | 0 |
| 16,000 | 4 | 16,080 | 5,088.7 | 6.60 | 8.41 | 34.97 | 1/4* | 4/4 | 0 |
| 64,000 | 1 | 64,076 | 6,456.1 | 9.04 | 9.08 | 18.64 | 4/4 | 4/4 | 0 |
| 64,000 | 2 | 64,076 | 6,274.6 | 19.44 | 21.18 | 19.73 | 3/4* | 4/4 | 0 |
| 64,000 | 4 | 64,076 | 6,990.2 | 35.00 | 35.00 | 21.17 | 2/4* | 4/4 | 0 |
| 131,072 | 1 | 131,108 | 5,921.3 | 19.11 | 25.14 | 19.62 | 3/4* | 4/4 | 0 |
| 131,072 | 2 | 131,108 | 6,723.0 | 19.48 | 34.77 | 226.16† | 0/4* | 4/4 | 0 |
| 131,072 | 4 | 131,108 | 6,953.0 | 74.01 | 74.02 | 21.65 | 3/4* | 4/4 | 0 |
| 250,000 | 1 | 249,903 | 6,436.7 | 37.67 | 37.70 | 19.87 | 2/4* | 4/4 | 0 |
| 250,000 | 2 | 249,903 | 6,683.2 | 74.07 | 74.10 | 20.23 | 3/4* | 4/4 | 0 |
| **Total** | — | — | **Peak 6,990.2** | — | — | — | **36/56 (64.3%)** | **56/56 (100%)** | **0** |

\* "Strict JSON" is recomputed from the raw `*-requests.jsonl` content with `json.loads` on the whole answer: a Markdown-fenced answer, or an answer with trailing text or a repeated object, fails. Every cell's values were still extracted (`Exact Values` 56/56). For example, none of the four 16K C1 answers parses strictly. The `</think>` leakage in the reasoning parser (`glm45`) is a likely cause, not verified here.  
† In `ctx-131072 C2`, one wave overlapped decode of request 1 with chunked prefill of request 2, inflating `estimated_tpot_p50` to 226.16 ms while `ctx-131072 C4` (synchronized 4-way prefill followed by 4-way decode) returned to 21.65 ms.

![Long-context prefill and latency](context.png)

## 5. Additional Charts & Raw File Integrity

- Story-layout charts: [`story/concurrency.png`](story/concurrency.png), [`story/context.png`](story/context.png) (plus `.svg` equivalents in both root and `story/`).
- Raw git-ignored artifacts (`*-requests.jsonl`, `*.prom`, `telemetry.log`, `ctx/*.jsonl`, `*.log`): 77 SHA-256 lines (75 original plus `sglang-serve.log` and `bench-20261127-sglang-tp8.log`, appended later) in to `projects/glm/raw-files.sha256`.
- Note on `ctx-4000` C1–C2 latency tail: `sglang-serve.log` logged one-time runtime device-loading of Triton kernel `_kpool_build_ragged_layout_kernel` at `20:57:27` and `20:57:59` during the initial `ctx-4000` waves (`ttft_p95` 3.83–8.58 s); the 16K C1 cell (4,004.8 input tok/s) falls inside the `ctx-4000 C4` to `ctx-250000 C2` run order and below the 5,635 tok/s floor, so the steady range is not established. Stall-free running is not verified.

## Plot commands

```powershell
.\.venv-benchmark-checks\Scripts\python.exe lib/plot_bench.py projects/glm/evidence/20261127-glm53-c550-sglang --output projects/glm/evidence/20261127-glm53-c550-sglang --utc-offset-hours 8 --environment "8x MetaX C550, TP8, SGLang 0.5.19, BF16 KV, no spec" --name "GLM C550, no speculative decoding" --ylim output_tps=0,6000 --ylim decode_tps=-30,300 --ylim ttft_p50=0.1,300
.\.venv-benchmark-checks\Scripts\python.exe lib/plot_bench.py projects/glm/evidence/20261127-glm53-c550-sglang --output projects/glm/evidence/20261127-glm53-c550-sglang/story --layout story --utc-offset-hours 8 --environment "8x MetaX C550, TP8, SGLang 0.5.19, BF16 KV, no spec" --name "GLM C550, no speculative decoding"
```

`lib/plot_bench.py` SHA-256 `b50f4c12a1330e1964e43d250705d73df3f115598e77e9536ee1b3dce9fdbf5d`. The wide charts share y limits with the other 27 November runs (`--ylim`) so they compare side by side; the story charts scale to their own data.
