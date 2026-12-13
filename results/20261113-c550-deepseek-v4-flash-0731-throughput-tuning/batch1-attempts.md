# Batch-1 decode attempts on the 0731 profile

Date: 13 November 2026, SSH port 31468, eight C550 GPUs, MetaX vLLM 0.28.0 / vllm-metax 0.28.0 (`+g666b8f.d20260929.maca3.8.2.401.torch2.10.0`), mcoplib 0.4.13.

Baseline for comparison, tuned profile (util 0.90, 384 sequences, `--async-scheduling`), 8 sequential requests with a 512-token cap: 62.6 output tok/s, TPOT p50 15.6 ms. Re-measured after all attempts below: 63.2 tok/s, 15.5 ms. The profile is unchanged.

## MTP speculative decoding: blocked by a loader key mismatch

The checkpoint ships MTP weights: `model-mtp-00000/1/2.safetensors`, `num_nextn_predict_layers: 1`, keys named `mtp.0.*`, `mtp.1.*`, `mtp.2.*`, including `mtp.0.main_proj` and `mtp.0.main_norm`.

`--speculative-config {"method":"mtp","num_speculative_tokens":1}` resolved the architecture `DeepSeekV4MTPModel`, then failed in the vendor loader:

```
File ".../vllm_metax/models/deepseek_v4/metax/mtp.py", line 483, in load_weights
KeyError: 'model.layers.43.mtp_block.main_norm.weight'
```

The vendor loader rewrites checkpoint names into `model.layers.<43+i>.mtp_block.*` and then looks that name up in its own parameter dictionary, which does not contain it. Log: `server-logs/vllm-20261113-150259.log`. Renaming checkpoint keys or patching vendor code falls under the workspace rule to stop on unsupported-runtime workarounds (`AGENTS.md`).

## DSpark speculative decoding: reaches an NVIDIA-only kernel

30 October showed DSpark failing on `'DSparkDeepseekV4ForCausalLM' object has no attribute 'mask_hidden'`. `mask_hidden` is read by `vllm/v1/spec_decode/llm_base_proposer.py:1420`, the V1 proposer. The attribute belongs to the V2 model runner's speculator, which MetaX disables by default (`vllm_metax/platform.py:1035`, "v2 model runner is still under development and not fully tested on Maca platform").

With `VLLM_USE_V2_MODEL_RUNNER=1`:

- BF16 KV: `AssertionError: DeepseekV4 fp8_ds_mla layout only supports fp8 kv-cache, got bfloat16` (`vllm_metax/models/deepseek_v4/attention.py:115`). Log: `server-logs/vllm-20261113-150905.log`.
- Plus `--kv-cache-dtype fp8`: the draft model loaded (`DSpark draft model loaded: 93 params`), then the profile run crashed. The traceback runs through `vllm/v1/worker/gpu/spec_decode/dspark/speculator.py` into **`vllm/models/deepseek_v4/nvidia/dspark.py`** and `vllm/model_executor/kernels/mhc/tilelang.py`, ending in `AttributeError: 'NoneType' object has no attribute 'dynamic'`, followed by illegal memory access on every worker. Log: `server-logs/vllm-20261113-151145.log`.

So the V2 path selects vLLM's NVIDIA DSpark implementation; `vllm_metax` has its own `metax/dspark.py`, but it is not registered for that path. This needs vendor support, not a flag.

## GPU n-gram speculative decoding: 7x slower on free-form text

`--speculative-config {"method":"ngram_gpu","num_speculative_tokens":4,"prompt_lookup_max":4,"prompt_lookup_min":2}` started and passed the smoke test. The plain `ngram` method is rejected with async scheduling on ("async scheduling is only supported with EAGLE/MTP/Draft Model/NGram GPU/DSpark"), so the GPU variant was used.

Batch-1, same 8 requests: **8.7 output tok/s, TPOT 112 ms**, against 62.6 tok/s and 15.6 ms without it. Acceptance was 918 of 31,184 draft tokens, 2.9%. Each step drafts 4 tokens and nearly all are rejected, so the extra work is wasted. Run: `runs/ngram4-b1x/`.

n-gram drafting predicts repeats of text already in the context, and these prompts ask for new prose. A workload that quotes a long document back could behave differently; this one should not use it.

## CPU KV offloading: out of memory, then a hang

vLLM 0.28 has `--kv-offloading-size GiB` with `--kv-offloading-backend {native,lmcache}`, which adds an `OffloadingConnector` and a CPU mmap tier in `/dev/shm` (1.4 TB available).

- 240 GiB at util 0.90: the 257.69 GB mmap was created, then workers failed with `CUDA error: out of memory`. At 0.90 only about 1.6 GiB per card is free, and the connector needs GPU staging buffers. Log: `server-logs/vllm-20261113-153516.log`.
- 120 GiB at util 0.85: weights loaded in 20.35 s, then startup hung, repeating `No available shared memory broadcast block found in 60 seconds` until the 540 s timeout. The graceful stop did not finish in 120 s; the seven workers needed `kill -9`. vLLM removed its own mmap file, GPUs returned to 858 MiB, and the model RAM copy and keeper (PID 1297424) were untouched. Log: `server-logs/vllm-20261113-153956.log`.

Offloading helps prefix reuse across turns rather than batch-1 decode speed, so it stays off until the hang is understood.

## MetaX env knobs: no measurable change at batch-1

`vllm_metax/envs.py` exposes `MACA_VLLM_ENABLE_MCTLASS_FUSED_MOE` (default on), `MACA_VLLM_ENABLE_MCTLASS_PYTHON_API` (on), `VLLM_METAX_OPTIMIZED_DP_ALL2ALL` (on), `VLLM_METAX_USE_SGL_FUSED_MOE_GROUPED_TOPK` (off), `VLLM_METAX_ENABLE_FA_SPLIT_FORWARD`, `VLLM_METAX_SUPPORTS_FP8`, `VLLM_METAX_USE_FP8_WO_A`, `VLLM_METAX_USE_FLASHINFER_SAMPLER` (off), and `USE_VLLM_TRITON_EXPERT` (off).

Two single-variable restarts, same 8-request batch-1 measurement, both answering `1361` at temperature 0:

| Setting | Output tok/s | TPOT p50 |
| --- | ---: | ---: |
| Profile as shipped | 62.6 and 63.2 | 15.5-15.6 ms |
| `VLLM_METAX_USE_SGL_FUSED_MOE_GROUPED_TOPK=1` | 62.7 | 15.5 ms |
| `MACA_VLLM_ENABLE_MCTLASS_FUSED_MOE=0` | 61.7 | 15.6 ms |

Both are within run-to-run noise, so the profile keeps the vendor defaults. This closes open item 3 in the plan (the MCTlass toggle comparison): turning MCTlass fused MoE off does not help batch-1, and the SGLang grouped-topk kernel does not either.
