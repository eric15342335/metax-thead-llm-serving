# Qwen4-35B-A3B TP1 (no MTP) benchmark on SGLang 1.0.0

2026-12-15, 1 x C550, SGLang 1.0.0. The W8A8 checkpoint (`qwen4_moe`, native in
the 1.0.0 wheel) served on a single card with the validated TP8 profile's flags,
changed only in `--tp 1`, `CUDA_VISIBLE_DEVICES=0`, port 31001 and the served
name `qwen4-tp1-nospec`; launched directly via `sglang.launch_server` from the
RAM-staged copy under `/root/deepseek-w8a8/` (74 GB, 33 shards). Same matrix,
sampler and tools as the TP8 sweep (`results/20261215-c550-qwen4-35b-a3b-w8a8-tp8-sglang100`),
run with `lib/bench_matrix.py` (`manifest.json`): `--short-levels
1,2,4,8,16,32,64 --context-source rfc9293.txt --context-targets 32000
--context-levels 1,2,4 --context-requests 4`. Reasoning effort low, temperature
1.0, seed 42, 2 waves per level with at least 16 requests; no reasoning parser,
so reasoning and answer stream as one `content` field (all counts include
reasoning).

Server settings (from `server-info.json`): `tp_size` 1, `mem_fraction_static`
0.85, `max_running_requests` 128, `context_length` 262144, `kv_cache_dtype`
bfloat16, `page_size` 64, `max_mamba_cache_size` 320, `mamba_ssm_dtype`
bfloat16, `attention_backend` triton with `linear_attn_decode_backend` triton,
`disable_radix_cache` true with `--enable-linear-replayssm`,
`speculative_algorithm` None, prefill CUDA graphs off, decode CUDA graphs bs
1-128 (captured in 35.7 s, 1.05 GB), `chunked_prefill_size` 4096. Weights took
52 s to load (35.40 GB). The 320 mamba slots fit at TP1 without halving (conv
state 0.44 GB + ssm state 9.40 GB); the KV pool came out at
`max_total_num_tokens` 373,568 tokens against the TP8 run's 4,409,792 — the
single card holds the whole model plus the whole 320-slot SSM pool (9.40 GB)
plus bf16 KV, leaving 6.17 GB after graph capture.

One client-side fix, no server drift: `serving_sweep.py`'s endpoint is
hardcoded to `http://127.0.0.1:8000`, so the remote copy was patched to port
31001 before the run (the same thing the batch-1 run did with its own
`ENDPOINT`). A first bench attempt with the unpatched client completed the
whole short stage and died at the long-context preparation (the tokenizer
probe refused on 8000); the published manifest is the full rerun, short and
context stages from one process. No speculative flags anywhere; the
checkpoint's hybrid MTP head stays unexercised.

## Short prompts, 512-token answers

Every request hit the 512-token cap, so these runs measure decode of reasoning
text, same as the TP8 run.

| Clients | Requests | Output tok/s | Per client | TTFT p50 (s) | TPOT p50 (ms) | Latency p50 (s) | TP8 sweep | TP8 per client |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 67.5 | 67.5 | 0.17 | 14.5 | 7.6 | 64.8 | 64.8 |
| 2 | 16 | 116.4 | 58.2 | 0.31 | 16.6 | 8.8 | 119.4 | 59.7 |
| 4 | 16 | 213.4 | 53.3 | 0.32 | 18.1 | 9.6 | 222.6 | 55.7 |
| 8 | 16 | 350.2 | 43.8 | 0.34 | 21.9 | 11.5 | 443.5 | 55.4 |
| 16 | 32 | 594.6 | 37.2 | 0.34 | 26.3 | 13.8 | 690.8 | 43.2 |
| 32 | 64 | 927.7 | 29.0 | 0.35 | 33.8 | 17.6 | 1,248.6 | 39.0 |
| 64 | 128 | 1,298.8 | 20.3 | 0.48 | 48.3 | 25.2 | 1,804.6 | 28.2 |

Single-stream decode beats the TP8 sweep (67.5 vs 64.8 tok/s; TPOT 14.5 ms
vs 14.9 ms), confirming the TP8 README's reading that sharding a 3B-active MoE
over eight GPUs costs more at batch 1 than it buys — and lands close to the
checkpoint's own TP1 batch-1 baseline (83.3-84.5 tok/s greedy,
from an earlier run that is not published; that run sampled at
temperature 0 with its own bench_b1.py, so the 67.5 measured here is not
directly comparable to its 83.5). Saturation is where TP1 pays: aggregate
throughput tops out at 1,298.8 tok/s at c64 against TP8's 1,804.6 (72%), and
per-client decode falls to 20.3 tok/s where the TP8 run held 28.2. TTFT stays
under 0.5 s through c64 because there is no cross-GPU prefill coordination;
TP8 queued prefill to 2.26 s at c64.

## Long prompts, ~32,000-token prompts, 256-token answers

Prompts are RFC 9293 text with three planted retrieval records (31,991 prompt
tokens measured with the server's tokenizer; 127,964 prompt tokens in total for a
four-request case). Four requests per case; all answers stopped naturally.

| Clients | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | Output tok/s (aggregate) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 5.60 | 11.84 | 14.6 | 10.6 |
| 2 | 5.96 | 15.24 | 47.0 | 11.6 |
| 4 | 14.80 | 26.35 | 180.6 | 10.4 |

32k-token prefill takes 5.6 s for one client (about 5,700 prompt tokens/s,
against TP8's 3.3 s / 9,750). Per-request decode at c1 matches the short-prompt
TPOT (14.6 ms vs 14.5 ms); the c4 case pays four 32k decodes sharing one
card's budget, with TPOT at 180.6 ms (TP8: 128.6 ms). The 373,568-token KV
pool holds the 4 x 32k workload comfortably.

Files: `manifest.json`, `server-info.json`, `ctx/`, `ctx-32000/`, `short/`,
charts (`concurrency.png`, `context.png` + svg) and
`tables.md`. `run.yaml` holds the metadata. Chart y ranges were pinned as in
the TP8 run (`--ylim ttft_p50=0.1,100 --ylim output_tps=5,3000`). The server
was left running on GPU 0 at 127.0.0.1:31001 after the run. This run, the
TP1 + MTP run (GPU 1), the TP2 run (GPUs 2-3) and the TP2 + MTP run (GPUs 4-5)
all ran at the same time on one machine.
