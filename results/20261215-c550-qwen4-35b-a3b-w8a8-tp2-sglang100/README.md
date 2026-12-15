# Qwen4-35B-A3B TP2 benchmark on SGLang 1.0.0

2026-12-15, 2 x C550, SGLang 1.0.0. The validated TP8 profile
(`serve/c550/models/qwen4-35b-a3b-w8a8-sglang.env`) sharded over two cards
instead of eight: same flags, only `--tp 2`, `CUDA_VISIBLE_DEVICES=2,3`, port
31003 and served name `qwen4-tp2-nospec` changed (direct nohup launch, recorded in `run.yaml`; it ran on GPUs 2,3 at the same time as the TP1 (GPU 0),
TP1 + MTP (GPU 1) and TP2 + MTP (GPUs 4,5) runs on the same machine). Speculative decoding
off; the checkpoint's hybrid MTP head stays unexercised. Weights came from the
live RAM stage `/root/deepseek-w8a8/model-ram-qwen4-35b-a3b-w8a8-sglang-20261215-121718`
(33 shards, 18.35 GB of weights per rank, 31 s load).

Server settings (from `server-info.json`): `served_model_name` qwen4-tp2-nospec,
`tp_size` 2, `ep_size` 1, `mem_fraction_static` 0.85, `max_running_requests`
128, `context_length` 262144, `kv_cache_dtype` bfloat16, `page_size` 64, `max_mamba_cache_size` 320 (320 slots still fit at TP2; no halving
was needed), `mamba_ssm_dtype` bfloat16, attention and linear-attn-decode
backends triton, radix cache off with `--enable-linear-replayssm` and
`mamba_radix_cache_strategy no_buffer`, `speculative_algorithm` None,
`max_total_num_tokens` 2,784,448 KV tokens (13.28 GB K + 13.28 GB V per rank),
prefill CUDA graphs off, decode CUDA graphs bs 1-128, `chunked_prefill_size`
4096. The `SGLANG_GDN_CHUNK_H_NUM_STAGES=1` pin from the profile carried over
(C550 64 KiB shared-memory limit).

Measured with `lib/bench_matrix.py` (`manifest.json`): `--short-levels
1,2,4,8,16,32,64 --context-source rfc9293.txt --context-targets 32000
--context-levels 1,2,4 --context-requests 4` — the same matrix as the TP8 sweep
`results/20261215-c550-qwen4-35b-a3b-w8a8-tp8-sglang100`. Reasoning effort low,
temperature 1.0, seed 42, 2 waves per level with at least 16 requests, answers
capped at 512 tokens; 32k prompts are RFC 9293 with three planted retrieval
records, 256-token cap. The serving port defaults to 8000, so the run set
`SERVING_BASE_URL=http://127.0.0.1:31003` (recorded in `run.yaml`). Reasoning streams as one `content` field (no parser on
this checkpoint); all counts include reasoning tokens.

## Short prompts, 512-token answers

Every request hit the 512-token cap, so these runs measure decode of reasoning
text.

| Clients | Requests | Output tok/s | Per client | TTFT p50 (s) | TPOT p50 (ms) | Latency p50 (s) | TP8 sweep | TP1 batch-1 baseline |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 64.4 | 64.4 | 0.19 | 15.2 | 7.9 | 64.8 | 83-84 |
| 2 | 16 | 123.7 | 61.9 | 0.36 | 15.5 | 8.3 | 119.4 | |
| 4 | 16 | 210.4 | 52.6 | 0.36 | 18.3 | 9.7 | 222.6 | |
| 8 | 16 | 412.6 | 51.6 | 0.36 | 18.7 | 9.9 | 443.5 | |
| 16 | 32 | 657.4 | 41.1 | 0.38 | 23.6 | 12.5 | 690.8 | |
| 32 | 64 | 1,128.8 | 35.3 | 0.38 | 27.6 | 14.5 | 1,248.6 | |
| 64 | 128 | 1,620.7 | 25.3 | 0.42 | 38.7 | 20.1 | 1,804.6 | |

Two GPUs reach 64.4 tok/s at batch 1 — within 1% of the TP8 server's 64.8, and
22% under this checkpoint's own TP1 baseline (83-84 tok/s,
from an earlier run that is not published, consistent with the earlier
TP2 deployment's ~82 tok/s). A quarter of the cards cost almost nothing at batch 1:
sharding a 3B-active MoE over eight GPUs, not the GPU count itself, is what the
batch-1 penalty buys. Saturation scales with the GPUs: 1,621 tok/s at c64 is 90%
of TP8's 1,805 on a quarter of the hardware — 810 aggregate tok/s per GPU
versus the TP8 run's 226. Per-request decode at c64 drops to 25.9
tok/s (TPOT 38.7 ms) where TP8 held 33.0 tok/s per stream (30.3 ms) — the smaller
cluster spends its advantage on aggregate throughput, and TTFT at c64 stays at
0.42 s where TP8 queued 2.26 s.

## Long prompts, 31,991-token prompts, 256-token answers

Prompts measured with the server's tokenizer (31,991 prompt tokens each). Four
requests per case; answers stop naturally at about 95 tokens rather than
reaching the 256-token cap, so the decode columns measure short answers; the
prefill columns are the comparable ones.

| Clients | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | Output tok/s (aggregate) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 3.66 | 4.49 | 15.3 | 17.6 |
| 2 | 5.61 | 7.40 | 32.2 | 21.5 |
| 4 | 9.68 | 14.26 | 71.7 | 23.0 |

32k-token prefill takes 3.66 s for one client (about 8,740 prompt tokens/s,
against TP8's 3.28 s / 9,750 on the same matrix). Answers stop naturally at
about 95 tokens, so the decode columns measure short answers, not a full
256-token decode. Per-request decode matches the short-prompt TPOT at c1 and
degrades with concurrency as four 32k decodes share the smaller KV budget.

Files: `manifest.json`, `server-info.json`, `ctx/`,
`ctx-32000/`, `short/`, charts (`concurrency.png`,
`context.png` + svg) and `tables.md`. `run.yaml` holds the metadata. The chart
y ranges were pinned (`--ylim ttft_p50=0.1,100 --ylim output_tps=5,3000`) as in
the TP8 run.
