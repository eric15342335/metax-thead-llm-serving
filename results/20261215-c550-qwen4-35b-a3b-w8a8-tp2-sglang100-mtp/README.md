# Qwen4-35B-A3B TP2 on SGLang 1.0.0, MTP (NEXTN) speculative decoding

2026-12-15, 2 x C550 (GPUs 4,5), SGLang 1.0.0, bf16 KV cache. Same deployment and workload as the same-day TP8 no-speculation sweep (`results/20261215-c550-qwen4-35b-a3b-w8a8-tp8-sglang100`) and the sibling TP2 no-spec run (`results/20261215-c550-qwen4-35b-a3b-w8a8-tp2-sglang100`), with NEXTN speculative decoding enabled against the checkpoint's bundled MTP head (`mtp_num_hidden_layers: 1`). First boot of a qwen4_moe speculative path on this wheel: the profile's first and only config came up clean, on GPUs 4,5 beside the other agents' instances (direct launch, no dsctl; port 31004, served name `qwen4-tp2-mtp`; the arguments are in `run.yaml`).

Server settings (from `server-info.json`): `served_model_name` qwen4-tp2-mtp, `tp_size` 2, `ep_size` 1, `mem_fraction_static` 0.85, `max_running_requests` 128, `context_length` 262144, `kv_cache_dtype` bfloat16, `max_mamba_cache_size` 320 (no halving needed), `speculative_algorithm` EAGLE (the NEXTN alias), `speculative_num_steps` 3, `speculative_eagle_topk` 1, `speculative_num_draft_tokens` 4, `speculative_adaptive` false, `enable_linear_replayssm_spec` true, `linear_replayssm_cache_len` 16, `attention_backend` triton, prefill CUDA graphs disabled, decode graphs bs 1-128 plus target-verify, draft-decode and draft-extend graphs (all captured cleanly). The KV pool shrank from 2,784,448 tokens (TP2 no-spec) to 2,342,848 — the draft pool and verify buffers cost about 16%, mild because this TP2 deployment has KV headroom to spare. Weights served from the live RAM copy under `/root/deepseek-w8a8/`.

## Why this config

The wheel wires the checkpoint's MTP head end to end. `hf_transformers/config.py` remaps the public `qwen4_moe` checkpoint to the `Qwen4ExpForConditionalGeneration` implementation; `configs/model_config.py` `_config_draft_model` rewrites the draft to `Qwen4ExpForCausalLMMTP` (1 full-attention layer, `num_nextn_predict_layers` 1); `models/qwen4_exp_mtp.py` implements that draft, including this checkpoint's 4-stream hyper-connection fusion (`mtp.fc_embedding` / `mtp.fc_hidden`, both present in the checkpoint), and `resolve_spec_hidden_size` carries the hc-flattened stream across the target→draft boundary. Spec config: NEXTN, steps 3, topk 1, draft tokens 4 — the fork's own `_auto_choose_speculative_params` default for unlisted architectures (3, 1, 4) and the same numbers the GLM-5.3-Flash prod spec profile runs. Adaptive spec stayed off: the only tuned adaptive config on this box is GLM-5.3-Flash's, which would not transfer, and a static 3/1/4 keeps this first measurement interpretable. The no-spec profile's `--enable-linear-replayssm` was swapped for `--enable-linear-replayssm-spec --linear-replayssm-cache-len 16` (the two flags are mutually exclusive, and GDN spec verify must drive the ring with the per-verify-commit protocol; this is the GLM-5.3-Flash MTP prod precedent). The NEXTN draft worker also needed `serve/c550/patches/sglang-flashinfer-fast-decode-plan.diff`, already applied to the installed wheel.

Measured with `lib/bench_matrix.py` (manifest.json): `--output /root/deepseek-w8a8/results/20261215-c550-qwen4-35b-a3b-w8a8-tp2-sglang100-mtp --short-levels 1,2,4,8,16,32,64 --context-source rfc9293.txt --context-targets 32000 --context-levels 1,2,4 --context-requests 4`. Reasoning effort low, temperature 1.0, seed 42, 2 waves per level with at least 16 requests.

## Short prompts, 512-token answers

Every request hit the 512-token cap, so these runs measure decode of reasoning text. Per-client tok/s is aggregate output divided by concurrent clients.

| Clients | Requests | Output tok/s | Per client | TTFT p50 (s) | TPOT p50 (ms) | Latency p50 (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 119.3 | 119.3 | 0.21 | 8.0 | 4.3 |
| 2 | 16 | 221.4 | 110.7 | 0.22 | 8.4 | 4.5 |
| 4 | 16 | 361.2 | 90.3 | 0.24 | 10.3 | 5.5 |
| 8 | 16 | 616.0 | 77.0 | 0.31 | 11.5 | 6.2 |
| 16 | 32 | 949.0 | 59.3 | 0.32 | 15.9 | 8.4 |
| 32 | 64 | 1,427.1 | 44.6 | 0.42 | 20.2 | 10.7 |
| 64 | 128 | 1,905.4 | 29.8 | 0.46 | 31.5 | 16.4 |

## Long prompts, 32k tokens, 256-token answers

Prompts are RFC 9293 text with three planted retrieval records, measured with the server's tokenizer (31,991 prompt tokens per request, 127,964 in total for the four requests of a case). Four requests per case.

| Clients | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | Per-request tok/s | Aggregate output tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3.90 | 4.08 | 4.8 | 17.8 | 17.8 |
| 2 | 4.16 | 7.42 | 46.4 | 9.2 | 18.4 |
| 4 | 10.33 | 15.20 | 62.3 | 5.8 | 23.0 |

## Speculative decoding metrics

From the server log's `Decode batch` lines (the source log is not published), windowed per benchmark level (each level's window bounds the decode batches it scheduled; the batch sizes in a window are the ones the scheduler actually ran, so the short rows mix in ramp-up batch sizes). `speculative_num_steps` 3, `speculative_eagle_topk` 1, `speculative_num_draft_tokens` 4 throughout; accept rate is the fraction of drafted tokens accepted.

| Batch size (#running-req, dominant) | Samples (n) | Mean accept_len | Mean accept_rate | Mean agg tok/s | Peak agg tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1-2 (short c1) | 360 | 2.30 | 0.43 | 122.5 | 250.3 |
| 1-4 (short c2) | 190 | 2.26 | 0.42 | 230.4 | 490.1 |
| 3-8 (short c4) | 98 | 2.27 | 0.42 | 375.3 | 802.6 |
| up to 16 (short c8) | 50 | 2.22 | 0.41 | 647.0 | 868.2 |
| up to 16 (short c16) | 49 | 2.28 | 0.43 | 1,025.9 | 1,607.7 |
| up to 32 (short c32) | 52 | 2.28 | 0.43 | 1,517.8 | 2,060.9 |
| up to 64 (short c64) | 51 | 2.29 | 0.43 | 2,030.9 | 2,722.5 |
| 1 (ctx-32k c1) | 9 | 3.62 | 0.87 | 116.6 | 215.4 |
| 1-2 (ctx-32k c2) | 6 | 3.67 | 0.89 | 173.4 | 425.6 |
| 2-4 (ctx-32k c4) | 4 | 3.73 | 0.91 | 460.0 | 737.3 |

Accept length holds at 2.2-2.3 tokens of the 4-token verify window (3 draft steps) across the short sweep — about 0.46-0.47 acceptance per step. The 32k retrieval prompts accept far more (3.6-3.7 tokens, rate 0.87-0.91). Peak aggregate decode throughput reached 2,722 tok/s at short c64.

## Comparison

Against the same checkpoint and wheel without speculation: TP8 (`results/20261215-c550-qwen4-35b-a3b-w8a8-tp8-sglang100`, 8 GPUs) measured c1 65 tok/s and c64 1,805; this TP2 MTP run beats c1 by 84% (119.3 vs 64.8) on 2 GPUs instead of 8, and lands within 6% of TP8's c64 (1,905 vs 1,805) — a quarter of the cards. The like-for-like comparison, the same-day TP2 no-spec run (`results/20261215-c550-qwen4-35b-a3b-w8a8-tp2-sglang100`), measured c1 64.4 and c64 1,620.7 tok/s: speculation wins both levels, +85% at c1 and +18% at c64.

Context: the KV pool shrank from 2,784,448 (TP2 no-spec) to 2,342,848 tokens with the draft pool — about 16%, because the qwen4 draft is one layer against a much larger KV pool. The bench ran on GPUs 4,5 while the TP1 (GPU 0), TP1 + MTP (GPU 1) and TP2 (GPUs 2,3) runs were serving and benchmarking at the same time on the same machine, so CPU-side contention may color the tails.

Files: `manifest.json`, `server-info.json`, `ctx-32000/`, `short/`. The server log the spec table came from is not published. `run.yaml` holds the metadata.
