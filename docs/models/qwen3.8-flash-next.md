# Qwen3.8-Flash-Next W8A8 on 4 PPU-ZW810

Recipes: [C550](../../serve/c550/README.md), [PPU-ZW810](../../serve/ppu-zw810/README.md).

This deployment serves `Qwen4ExpForConditionalGeneration` (`qwen4_exp`) for text, image and
tool-call requests with the vllm-sail 0.31.1 PPU runtime at `/opt/qwen38-vllm-20261022`, using
tensor parallel 4. It was first served on 17 November 2026 on the PPU-ZW810 instance of that day.
The PPU and C550 launchers serve it under the unified request model id `qwen3.8-flash-next`; OpenAI
requests send that id, not the script or checkpoint name.

| Location | Purpose |
| --- | --- |
| [server/serve.sh](../../serve/ppu-zw810/qwen3.8-flash-next/serve.sh) | Launch script, copied to `/root/qwen38/scripts/serve.sh`. Extra arguments after the RAM folder override its flags |
| [server/serve-sglang-c550.sh](../../serve/c550/qwen3.8-flash-next/serve-sglang-c550.sh), [server/tp4.env](../../serve/c550/qwen3.8-flash-next/tp4.env) | SGLang launcher for the MetaX C550 deployment and the only profile beside its own TP8 defaults. Copied to `/root/qwen38/serve-sglang.sh` |
| [server/smoke.py](../../serve/ppu-zw810/qwen3.8-flash-next/smoke.py) | Acceptance test for image, text, thinking and tool calls; exits 0 only when all pass |
| [server/sdpa_repro.py](../../serve/ppu-zw810/qwen3.8-flash-next/sdpa_repro.py) | Single-device standalone repro of the PyTorch attention hang on PPU |
| ../../lib/ram_stage.py | Shared RAM copier, used unchanged |
| ../../lib/bench_matrix.py, serving_sweep.py, prepare_context_cases.py | Shared benchmark tools, copied flat to `/root/qwen38/bench/` |

## Checkpoint

The checkpoint is a colleague's T-Head export at
`<shared-store>/<colleague>/Qwen3.8-Flash-Next-MoE-Quant-W-INT8-PerChannel-A-INT8-PerToken`, with
an INT8 W8A8 language model and a BF16 vision tower. The MetaX export
(`$MODEL_STORE/qwen3.8-flash-next-w8a8`) does not serve images on this runtime: its
vision linears are INT8 with bias, so calls route to ACEXT (not installed) and fall to the
`cutlass_scaled_mm` stub (`NotImplementedError`). Its n-gram embedding shards also need a per-shard
`compression_config.ignore` list. Text-only serving (`--language-model-only`) works with it.

## Start

```bash
# on the server, as root
cd /root/qwen38
setsid nohup python3 scripts/ram_stage.py /root/qwen38/model-ram-NAME --source SRC_CHECKPOINT > logs/stage.log 2>&1 &   # keeper stays alive; wait for RAM_STAGE_READY.json
setsid nohup scripts/serve.sh /root/qwen38/model-ram-NAME > logs/serve-$(date +%Y%m%d-%H%M%S).log 2>&1 < /dev/null &
curl -sf http://127.0.0.1:8000/health && /opt/qwen38-vllm-20261022/venv/bin/python -I scripts/smoke.py logs/smoke-$(date +%H%M%S)
```

Graph-mode startup takes about 4 minutes with a warm compile cache, or 18 minutes the first time.
Stop the server with `kill -TERM -- -PGID` on the `vllm serve` process group; a plain kill of the
API PID leaves the workers behind.

## Flags that matter

| Flag | Why |
| --- | --- |
| `--mm-encoder-attn-backend TRITON_ATTN` | Required for images. Under `TORCH_SDPA` (what <colleague> used), every real image hangs the workers until the engine dies on an RPC timeout. On PPU, PyTorch's flash and default SDPA kernels never return for BF16 head_dim 72 (the vision encoder: 1152 hidden / 16 heads) at 256 or more tokens. 64 tokens pass, and the efficient (0.002 s) and math (0.67 s) kernels pass at 784 and 1024 tokens. Startup profiling does not catch this; `sdpa_repro.py` reproduces it on one device without vLLM. |
| `--default-chat-template-kwargs '{"enable_thinking": false}'` | The chat template is non-thinking unless `enable_thinking` is true, but vLLM's `qwen3` reasoning parser assumes thinking is on when the kwarg is absent. Without this flag, every plain answer landed in `reasoning` with `content` null. Setting it makes the server default and parser agree; clients turn thinking on per request with `"chat_template_kwargs": {"enable_thinking": true}`. |
| `--tool-call-parser qwen3_xml` | Specified by the model card. In this build, `qwen3_xml` and `qwen3_coder` map to the same class (`Qwen3EngineToolParser`, `vllm/tool_parsers/__init__.py`), so switching changes nothing. Public reports of garbled `qwen3_xml` calls concern the older separate parser. |
| `--reasoning-parser qwen3` | Separates thinking from the answer when thinking is requested. |
| `VLLM_SAIL_USE_PLA=0` | A colleague's 9 November run used PLA (`VLLM_SAIL_USE_PLA=1`, `VLLM_GDN_DECODE_KERNEL=pla`, `--additional-config '{"gdn_prefill_backend": "pla"}'`) from a private `/opt/qwen38-vllm-20261022/optional/pla-b8f72a2-20261109` package, which provides FlashQLA CUDA kernels for the language model's Gated DeltaNet linear-attention layers. That package is not on the tenant drive or this host, so vllm-sail uses its Triton/FLA kernels instead. Vision is unaffected. |
| `--engram-config` | Keeps the n-gram embedding (PLE) on the device. |

## SGLang on MetaX C550

A second deployment serves the same checkpoint under SGLang 0.5.21 on MetaX C550 cards, launched by
[server/serve-sglang-c550.sh](../../serve/c550/qwen3.8-flash-next/serve-sglang-c550.sh) (`/root/qwen38/serve-sglang.sh`). Only
two configurations are kept:

| Deployment | How to start | Running requests | Mamba slots | `mem-fraction-static` | L3 |
| --- | --- | --- | --- | --- | --- |
| TP8, 8 cards, high concurrency | `bash /root/qwen38/serve-sglang.sh`, no profile | 448 | 2,240 | 0.84 | `SharedRAMHiCache`, 600 GB |
| TP4 + EP4, 4 cards | `PROFILE_ENV=/root/qwen38/tp4.env bash /root/qwen38/serve-sglang.sh` | 64 | 320 | 0.90 | SGLang `file`, 100G |

The TP8 numbers are the launcher's own defaults, so a bare start runs the real deployment. They
used to live in a `tp8-judge.env` profile; on 12 December 2026, a start that omitted `PROFILE_ENV`
silently served the node at 64 running requests for hours.

With both the prefix cache and the overlap scheduler on, `--max-running-requests` is capped at
`--max-mamba-cache-size / 5`. The two scale together: 448 running requests need 2,240 slots, and
512 would need 2,560. Because these slots come out of the static fraction, raising them shrinks the
KV token pool instead of asking for more HBM. `mem-fraction-static` is 0.84 because 0.86 ran out of
device memory. `HICACHE_L3_BACKEND` takes `dynamic`, `file` or `none`.

## Results

| Run | Summary |
| --- | --- |
| [bench-20261117-181304](../../results/20261117-ppu-zw810-qwen3.8-flash-next-bench-1813/README.md) (partial) | Short prompts reached 109 tok/s with 1 client and 5,367 tok/s with 256 clients, still rising at the `--max-num-seqs` cap. Prefill ran at 16–18K tok/s. Single-stream decode stayed flat at about 9–13 ms per token up to 250K context. Retrieval was 52/52 correct across 13 of the 15 long-context cases |
| [bench-20261117-231057](../../results/20261117-ppu-zw810-qwen3.8-flash-next-bench-2310/README.md) | Completed the 250K cases. With 2 or 4 clients, prefill fell to 7.6K tok/s (compared with 14.4K for one client) and TTFT p50 rose to 49–82 s; the cause is not yet known. Retrieval was 8/8 correct, with no preemptions |
| [bench-20261117-232607](../../results/20261117-ppu-zw810-qwen3.8-flash-next-bench-2326/README.md) | Short prompts at 256–1024 clients with `--max-num-seqs 1024`. Throughput peaked at 256 (5,839 tok/s) and fell to about 4,800 above that. No more than 448 requests ran at once while the rest queued, with TTFT at 38–50 s for 768–1024 clients. Keep 256 |
| [probe-20261119-185153](../../results/20261119-ppu-zw810-qwen3.8-flash-next-live-probe/README.md) | 1-minute snapshot under real agent traffic: ~68 running, 501 generated tok/s and 6,749 prompt tok/s (72% from prefix cache), KV at 33–36% of 2.17 M tokens, 0 preemptions. The container used 5.6/77 cores and 314/750 GB. Estimated at ~6% of the batch-1 bandwidth ceiling and ~26% of the 256-client ceiling (still memory-bound) |
| [ppu-bench-20261119-235857](../../results/20261119-ppu-zw810-qwen3.8-flash-next-bench/README.md) | Hardware microbenchmarks on the 4 idle PPUs measured 407 TFLOP/s BF16, ~668 TOPS INT8, ~2.09 TB/s HBM copy, and all-reduce at ~75 µs for small messages and 42 GB/s bus bandwidth at 256 MiB. Card-to-card copies ran at 42–90 GB/s depending on the pair. Batch-1 decoding looks bound by card-to-card syncs, not memory, with recomputed ceilings of ~9% at 1 client and ~36% at 256 |

Raw records are git-ignored and stay on disk beside each run's README.
