# Qwen3.8-Flash-Next W8A8 on 4 PPU-ZW810

Recipes: [C550](../../serve/c550/README.md), [PPU-ZW810](../../serve/ppu-zw810/README.md).

Text, image and tool-call serving of `Qwen4ExpForConditionalGeneration` (`qwen4_exp`) with the
vllm-sail 0.31.1 PPU runtime at `/opt/qwen38-vllm-20261022`, tensor parallel 4. First served
17 November 2026 on the PPU-ZW810 instance of that day.

| Location | Purpose |
| --- | --- |
| [server/serve.sh](../../serve/ppu-zw810/qwen3.8-flash-next/serve.sh) | The launch command. Copied to `/root/qwen38/scripts/serve.sh`; extra arguments after the RAM folder override its flags |
| [server/serve-sglang-c550.sh](../../serve/c550/qwen3.8-flash-next/serve-sglang-c550.sh), [server/tp4.env](../../serve/c550/qwen3.8-flash-next/tp4.env) | The SGLang launcher for the MetaX C550 deployment, and the only profile beside its own TP8 defaults. Copied to `/root/qwen38/serve-sglang.sh` |
| [server/smoke.py](../../serve/ppu-zw810/qwen3.8-flash-next/smoke.py) | Image, text, thinking and tool-call acceptance test; exits 0 only when all pass |
| [server/sdpa_repro.py](../../serve/ppu-zw810/qwen3.8-flash-next/sdpa_repro.py) | Standalone repro of the PyTorch attention hang on PPU (one device) |
| ../../lib/ram_stage.py | Shared RAM copier, used unchanged |
| ../../lib/bench_matrix.py, serving_sweep.py, prepare_context_cases.py | Shared benchmark tools; copied flat to `/root/qwen38/bench/` |

## Checkpoint

A colleague's T-Head export `<shared-store>/<colleague>/Qwen3.8-Flash-Next-MoE-Quant-W-INT8-PerChannel-A-INT8-PerToken`
(INT8 W8A8 language model, **vision tower in BF16**). The MetaX export
(`$MODEL_STORE/qwen3.8-flash-next-w8a8`) does not serve images on this runtime: its
vision linears are INT8 with bias, which routes to ACEXT, which is not installed, and falls to the
`cutlass_scaled_mm` stub (`NotImplementedError`). Its n-gram embedding shards also need a per-shard
`compression_config.ignore` list. Text-only (`--language-model-only`) works with it.

## Start

```bash
# on the server, as root
cd /root/qwen38
setsid nohup python3 scripts/ram_stage.py /root/qwen38/model-ram-NAME --source SRC_CHECKPOINT > logs/stage.log 2>&1 &   # keeper stays alive; wait for RAM_STAGE_READY.json
setsid nohup scripts/serve.sh /root/qwen38/model-ram-NAME > logs/serve-$(date +%Y%m%d-%H%M%S).log 2>&1 < /dev/null &
curl -sf http://127.0.0.1:8000/health && /opt/qwen38-vllm-20261022/venv/bin/python -I scripts/smoke.py logs/smoke-$(date +%H%M%S)
```

Graph-mode startup takes about 4 minutes with a warm compile cache (18 minutes the first time).
Stop with `kill -TERM -- -PGID` on the `vllm serve` process group; a plain kill of the API PID
leaves the workers.

## Flags that matter

| Flag | Why |
| --- | --- |
| `--mm-encoder-attn-backend TRITON_ATTN` | **Required for images.** With `TORCH_SDPA` (what <colleague> used) every real image hangs the workers and the engine dies on an RPC timeout. PyTorch's flash and default SDPA kernels on PPU never return for BF16 head_dim 72 (the vision encoder: 1152 hidden / 16 heads) at 256 or more tokens; 64 tokens pass, and the efficient (0.002 s) and math (0.67 s) kernels pass at 784 and 1024. Startup profiling does not catch it. `sdpa_repro.py` reproduces it on one device without vLLM. |
| `--default-chat-template-kwargs '{"enable_thinking": false}'` | The chat template is **non-thinking unless `enable_thinking` is true**, but vLLM's `qwen3` reasoning parser assumes thinking is on when the kwarg is absent, so every plain answer landed in `reasoning` with `content` null. This makes server default and parser agree. Clients turn thinking on per request with `"chat_template_kwargs": {"enable_thinking": true}`. |
| `--tool-call-parser qwen3_xml` | Model card's choice. In this build `qwen3_xml` and `qwen3_coder` are the same class (`Qwen3EngineToolParser`, `vllm/tool_parsers/__init__.py`), so switching changes nothing; the public reports of garbled `qwen3_xml` calls concern the older separate parser. |
| `--reasoning-parser qwen3` | Separates thinking from the answer when thinking is requested. |
| `VLLM_SAIL_USE_PLA=0` | A colleague's 9 November run used PLA (`VLLM_SAIL_USE_PLA=1`, `VLLM_GDN_DECODE_KERNEL=pla`, `--additional-config '{"gdn_prefill_backend": "pla"}'`) from a private `/opt/qwen38-vllm-20261022/optional/pla-b8f72a2-20261109` package: FlashQLA CUDA kernels for the Gated DeltaNet linear-attention layers of the language model. Not on the tenant drive or this host; without it vllm-sail uses its Triton/FLA kernels. It does not affect vision. |
| `--engram-config` | Keeps the n-gram embedding (PLE) on the device. |

## SGLang on MetaX C550

A second deployment of the same checkpoint, under SGLang 0.5.21 on MetaX C550 cards, launched by
[server/serve-sglang-c550.sh](../../serve/c550/qwen3.8-flash-next/serve-sglang-c550.sh) (`/root/qwen38/serve-sglang.sh`). Two
configurations are kept, and nothing else:

| Deployment | How to start | Running requests | Mamba slots | `mem-fraction-static` | L3 |
| --- | --- | --- | --- | --- | --- |
| TP8, 8 cards, high concurrency | `bash /root/qwen38/serve-sglang.sh`, no profile | 448 | 2,240 | 0.84 | `SharedRAMHiCache`, 600 GB |
| TP4 + EP4, 4 cards | `PROFILE_ENV=/root/qwen38/tp4.env bash /root/qwen38/serve-sglang.sh` | 64 | 320 | 0.90 | SGLang `file`, 100G |

The TP8 numbers are the launcher's own defaults, so a bare start is the real deployment. They used
to live in a `tp8-judge.env` profile, and a start that forgot `PROFILE_ENV` silently served the node
at 64 running requests for hours on 12 December 2026.

`--max-running-requests` is capped at `--max-mamba-cache-size / 5` with the prefix cache and the
overlap scheduler both on, so the two move together: 448 needs 2,240 slots, and 512 would need
2,560. The slots are allocated inside the static fraction, so raising them shrinks the KV token
pool rather than asking for more HBM. `mem-fraction-static` is 0.84 because 0.86 ran out of device
memory. `HICACHE_L3_BACKEND` takes `dynamic`, `file` or `none`.

## Results

| Run | Summary |
| --- | --- |
| [bench-20261117-181304](../../results/20261117-ppu-zw810-qwen3.8-flash-next-bench-1813/README.md) (partial) | Short prompts reach 109 tok/s with 1 client and 5,367 tok/s with 256 clients (still rising at the `--max-num-seqs` cap). Prefill runs at 16–18K tok/s. Single-stream decode is flat at about 9–13 ms per token up to 250K context. Retrieval was 52/52 correct. 250K with 2 and 4 clients was not run |
| [bench-20261117-231057](../../results/20261117-ppu-zw810-qwen3.8-flash-next-bench-2310/README.md) | Completes the 250K cases. With 2 or 4 clients, prefill falls to 7.6K tok/s (14.4K with one client) and TTFT p50 rises to 49–82 s; the cause is not yet known. Retrieval was 8/8 correct, with no preemptions |
| [bench-20261117-232607](../../results/20261117-ppu-zw810-qwen3.8-flash-next-bench-2326/README.md) | Short prompts at 256–1024 clients, with `--max-num-seqs 1024`. Throughput peaks at 256 (5,839 tok/s) and falls to about 4,800 above that. No more than 448 requests ran at once, and the rest queued (TTFT 38–50 s at 768–1024). Keep 256 |
| [probe-20261119-185153](../../results/20261119-ppu-zw810-qwen3.8-flash-next-live-probe/README.md) | 1-minute snapshot under real agent traffic: ~68 running, 501 generated and 6,749 prompt tok/s (72% from prefix cache), KV 33–36% of 2.17 M tokens, 0 preemptions; container used 5.6/77 cores and 314/750 GB. Estimated ~6% of the batch-1 bandwidth ceiling, ~26% of the 256-client ceiling (still memory-bound) |
| [ppu-bench-20261119-235857](../../results/20261119-ppu-zw810-qwen3.8-flash-next-bench/README.md) | Hardware microbenchmarks on the 4 idle PPUs: BF16 407 TFLOP/s, INT8 ~668 TOPS, HBM copy ~2.09 TB/s, all-reduce ~75 µs for small messages and 42 GB/s bus bandwidth at 256 MiB. Card-to-card copies 42–90 GB/s depending on the pair. Batch-1 decoding looks bound by card-to-card syncs, not memory; ceilings recomputed (~9% at 1 client, ~36% at 256) |

Raw records are git-ignored and stay on disk beside each run's README.
