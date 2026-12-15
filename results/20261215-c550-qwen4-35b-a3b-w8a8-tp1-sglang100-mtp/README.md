# Qwen4-35B-A3B TP1 on SGLang 1.0.0, MTP (NEXTN) speculative decoding

2026-12-15, 1 x C550, SGLang 1.0.0. First exercise of speculative decoding for
the Qwen4-35B-A3B W8A8 checkpoint's built-in MTP head (`mtp_num_hidden_layers`
1) on the 1.0.0 wheel, at TP=1 on GPU 1 with the standard TP8-equivalent
profile. Booted on the first attempt and beat the same-wheel TP1 no-spec
run at every concurrency level.

## Server settings (from `server-info.json`)

`served_model_name` qwen4-tp1-mtp, `tp_size` 1 (GPU 1 only), port 31002,
`mem_fraction_static` 0.85, `max_running_requests` 128, `context_length`
262144, `kv_cache_dtype` bfloat16, `page_size` 64 (forced by the checkpoint's
QSA compressed-KV indexer), `max_mamba_cache_size` 320, `mamba_ssm_dtype`
bfloat16, `attention_backend` triton with `linear_attn_decode_backend` triton,
prefill CUDA graphs off, decode CUDA graphs bs 1-128, `disable_radix_cache`,
`chunked_prefill_size` 4096, `speculative_algorithm` EAGLE (NEXTN) with
`speculative_num_steps` 2, `speculative_eagle_topk` 1,
`speculative_num_draft_tokens` 3, draft path = the target checkpoint (the
wheel's NEXTN handler defaults the draft to the target path for
`Qwen4ExpForConditionalGeneration`, which is what the `qwen4_moe` checkpoint
maps to). The hybrid linear-attention layers verify through
`enable_linear_replayssm_spec` instead of the no-spec run's
`enable_linear_replayssm` — the two flags share the ring storage but drive it
with incompatible cursor protocols and the fork refuses both together. The KV
pool is 147,776 tokens (`max_total_num_tokens`) against 373,568 for the
same-wheel TP1 no-spec run — the draft pool and verify buffers take 60% of the
no-spec pool, and 320 mamba slots still fit without halving (the no-spec
run's 0.5.21-era TP1 deployment needed `max_mamba_cache_size` 160). Boot
pinned `SGLANG_GDN_CHUNK_H_NUM_STAGES=1` as in every C550 qwen4 run (the
default 2 exceeds the 64 KiB shared-memory block). Weights served from the RAM
copy under `/root/deepseek-w8a8/` (the instance's staged
`model-ram-qwen4-35b-a3b-w8a8-sglang-20261215-121718`, symlink-backed by the
RAM keeper process, which stays alive).

## Does MTP work for qwen4_moe on this wheel?

Yes, unmodified. The 1.0.0 wheel ships the full NEXTN/EAGLE path for this
checkpoint: the target's `qwen4_moe` type maps to `Qwen4ExpForConditionalGeneration`
(`hf_transformers/config.py:322`), the draft handler rewrites the architecture
to `Qwen4ExpForCausalLMMTP` and shrinks the draft to the checkpoint's built-in
one-layer full-attention MTP head (`model_config.py:1301`), and the draft's
weight loader remaps the checkpoint's top-level `mtp.*` tensors
(`models/qwen3_5_mtp.py:390`). The one deployment prerequisite is already on
the instance: `serve/c550/patches/sglang-flashinfer-fast-decode-plan.diff`,
without which the EAGLE draft worker dies at import (`eagle_worker_v2.py:15`
imports `flashinfer.fast_decode_plan`, which the MetaX 0.2.6 flashinfer wheel
predates). No qwen4-specific
patch was needed; the server booted on the first attempt with
`--speculative-algorithm NEXTN --speculative-num-steps 2
--speculative-eagle-topk 1 --speculative-num-draft-tokens 3
--enable-linear-replayssm-spec`.

Speculative metrics across the run's decode logs (937 decode-batch reports):
accept length p50 2.06, mean 2.08, p95 2.50 of the 3-token verify window
(2 draft steps), accept rate p50 0.53, mean 0.54.

## Short prompts, 400-word essay answers, 512-token cap

Reasoning effort low, temperature 1.0, seed 42, 2 waves per level with at
least 16 requests. Measured with `lib/bench_matrix.py` (`manifest.json`), the
same matrix as the TP8 run. Provenance caveat: the manifest's argv points at a
remote copy of the driver, and that copy's commit was not recorded (`tool_commit`
is null in every manifest); `run.yaml` records the `lib/bench_matrix.py` state
at eb9a51b the run was launched from, so the executed copy's version is
assumed, not evidenced.

| Clients | Output tok/s | Req/s | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | Latency p50 (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 96.1 | 0.19 | 0.19 | 4.07 | 8.5 | 117.9 | 4.5 |
| 2 | 184.2 | 0.36 | 0.20 | 1.24 | 9.7 | 103.2 | 5.2 |
| 4 | 312.0 | 0.61 | 0.22 | 1.70 | 11.4 | 87.5 | 6.0 |
| 8 | 524.8 | 1.03 | 0.62 | 0.92 | 13.3 | 75.1 | 7.6 |
| 16 | 685.4 | 1.34 | 1.66 | 4.10 | 18.2 | 54.9 | 11.2 |
| 32 | 1,185.2 | 2.31 | 1.27 | 2.38 | 23.2 | 43.2 | 13.2 |
| 64 | 1,756.4 | 3.43 | 0.89 | 1.37 | 33.6 | 29.8 | 18.0 |

Against the same wheel at TP1 without speculation
(`results/20261215-c550-qwen4-35b-a3b-w8a8-tp1-sglang100`): +42% at c1 (96.1
vs 67.5 tok/s), +58% at c2, +46% at c4, +50% at c8, +15% at c16, +28% at c32,
+35% at c64 (1,756 vs 1,299 tok/s). MTP wins at every level on one GPU — the
3B-active MoE leaves idle compute for draft-and-verify at every concurrency
this GPU can schedule, unlike the TP8 case where saturation erased the gain by
c64. Against the TP8 no-spec run
(`results/20261215-c550-qwen4-35b-a3b-w8a8-tp8-sglang100`): TP1 + MTP beats
TP8 without speculation at c1 through c8 (96.1 vs 64.8 at c1; 525 vs 444 at c8),
is level at c16 (685.4 vs 690.8) and trails at c32 (1,185 vs 1,249) and c64
(1,756 vs 1,805, within 3%). Against the GLM-5.3 TP8 run without speculation
(`results/20261215-c550-glm-5.3-flash-tp8-sglang100`, 53.8 at c1, 979.3 at
c64), one C550 with MTP leads at every level. The per-request decode at c1 (1 / TPOT p50 = 117.9 tok/s) is
the fastest single-stream decode measured for this checkpoint, against the
no-spec TP1 batch-1 baseline of 83-84 tok/s
(an earlier run that is not published) and 67 tok/s for the
same-wheel TP1 no-spec run.

## Long prompts, 31,991-token prompts

Four requests per case; the answers stop naturally at about 90 tokens, so the
decode columns measure short answers.

| Clients | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | Output tok/s (aggregate) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 5.98 | 12.07 | 5.8 | 10.6 |
| 2 | 9.33 | 16.77 | 35.4 | 12.3 |
| 4 | 15.87 | 27.92 | 158.2 | 12.6 |

32k prefill is unchanged by speculation and slightly slower (TTFT p50 5.98 s
vs 5.60 s no-spec — the draft carries prefill-side overhead). Decode is where
MTP pays: c1 TPOT p50 drops from 14.6 ms to 5.8 ms (2.5x), c2 from 47.0 to
35.4, c4 from 180.6 to 158.2.

Files: `manifest.json`, `server-info.json`, `ctx/`, `ctx-32000/`, `short/`,
charts (`concurrency.png`, `context.png` + svg) and
`tables.md`. `run.yaml` holds the metadata. The chart y ranges were pinned
(`--ylim ttft_p50=0.1,100 --ylim output_tps=5,3000`) as in the TP8 run,
because the auto log-scale ticks escaped the figure with this data.

Deployment: launched via `nohup launch.sh` from `/root/qwen4-mtp/` (the script
is not published; the profile's flags are recorded in `server-info.json`); the
server was left up after the run. It ran on GPU 1 at the same time as the TP1
run (GPU 0), the TP2 run (GPUs 2-3) and the TP2 + MTP run (GPUs 4-5), all on one
machine.
