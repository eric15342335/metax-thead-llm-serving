# Qwen4-35B-A3B TP8 benchmark on SGLang 1.0.0

2026-12-15, 8 x C550, SGLang 1.0.0. First full benchmark of the Qwen4-35B-A3B
W8A8 checkpoint (`qwen4_moe`, native in the 1.0.0 wheel, no alias patch) through
the standard profile machinery: the model is served by
`serve/c550/models/qwen4-35b-a3b-w8a8-sglang.env` and this run validated it
(`./dsctl.sh test` PASS, then the full matrix below).

Server settings (from `server-info.json`): `served_model_name`
qwen4-35b-a3b-w8a8-int8, `tp_size` 8, `ep_size` 1, `mem_fraction_static` 0.85,
`max_running_requests` 128, `context_length` 262144, `kv_cache_dtype` bfloat16,
`page_size` 64 (forced by the checkpoint's QSA compressed-KV indexer),
`max_mamba_cache_size` 320, `mamba_ssm_dtype` bfloat16, `attention_backend`
triton with `linear_attn_decode_backend` triton, `disable_radix_cache` true with
`--enable-linear-replayssm`, `speculative_algorithm` None, `max_total_num_tokens`
4,409,792 KV tokens, prefill CUDA graphs off, decode CUDA graphs bs 1-128,
`chunked_prefill_size` 4096. Weights served from the RAM copy under
`/root/deepseek-w8a8/` (74 GB, 33 shards); no HiCache tier. One boot note: the
wheel's default `SGLANG_GDN_CHUNK_H_NUM_STAGES=2` asks 69,632 B of shared memory
per block against the C550's 65,536 limit, so the first GDN prefill dies with a
triton `OutOfResources`; the profile pins `SGLANG_GDN_CHUNK_H_NUM_STAGES=1`. The checkpoint carries
a hybrid MTP head (`mtp_num_hidden_layers` 1 in `config.json`); speculative
decoding is off here and unexercised for `qwen4_moe` on this wheel.

Measured with `lib/bench_matrix.py` (manifest.json): `--short-levels
1,2,4,8,16,32,64 --context-source rfc9293.txt --context-targets 32000
--context-levels 1,2,4 --context-requests 4`. Reasoning effort low, temperature
1.0, seed 42, 2 waves per level with at least 16 requests. The checkpoint's
tokenizer implements `apply_chat_template` in code and accepts
`reasoning_effort: low` natively; unlike the GLM runs there is no reasoning
parser, so reasoning and answer stream as one `content` field (all counts below
include reasoning).

## Short prompts, 512-token answers

Every request hit the 512-token cap (126 of 128 at c64), so these runs measure
decode of reasoning text, same as the GLM-5.3-Flash runs on this matrix.

| Clients | Requests | Output tok/s | Per client | TTFT p50 (s) | TPOT p50 (ms) | Latency p50 (s) | GLM TP8 no-spec |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 64.8 | 64.8 | 0.20 | 14.9 | 7.8 | 53.8 |
| 2 | 16 | 119.4 | 59.7 | 0.38 | 14.8 | 8.0 | 94.9 |
| 4 | 16 | 222.6 | 55.7 | 0.39 | 17.0 | 9.2 | 181.0 |
| 8 | 16 | 443.5 | 55.4 | 0.54 | 17.0 | 9.2 | 338.7 |
| 16 | 32 | 690.8 | 43.2 | 1.40 | 20.2 | 11.9 | 552.8 |
| 32 | 64 | 1,248.6 | 39.0 | 1.23 | 23.2 | 13.1 | 963.6 |
| 64 | 128 | 1,804.6 | 28.2 | 2.26 | 30.3 | 18.1 | 979.3 |

The last column is the 15 December GLM-5.3-Flash TP8 run without speculation on
the same image, matrix and sampler
(`results/20261215-c550-glm-5.3-flash-tp8-sglang100`). At
batch 1 the 35B-A3B decodes 64.8 tok/s — faster than GLM's 53.8 on the same
stack, but 22% under this checkpoint's own TP1 batch-1 baseline (83-84 tok/s,
from an earlier run that is not published): sharding a 3B-active MoE
over eight GPUs costs more in per-layer communication at batch 1 than it buys.
The gap closes as batches grow and the aggregate saturation is far higher:
1,805 tok/s at c64 versus GLM's 979, with
c64 TTFT at 2.26 s where GLM queued prefill for 17.45 s. TPOT stays under 31 ms
at c64 (GLM: 33.6 ms).

## Long prompts, 31,991-token prompts, 256-token answers

Prompts are RFC 9293 text with three planted retrieval records, measured with
the server's tokenizer (31,991 prompt tokens each). Four requests per case.
Unlike the GLM runs, the answers here stop naturally at about 90 tokens instead
of reaching the 256-token cap, so the decode columns measure short answers, not
a full 256-token decode; the prefill columns are the comparable ones.

| Clients | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | Output tok/s (aggregate) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 3.28 | 9.60 | 15.0 | 13.9 |
| 2 | 5.08 | 11.57 | 29.8 | 16.6 |
| 4 | 8.60 | 17.51 | 128.6 | 15.0 |

32k-token prefill takes 3.3 s for one client (about 9,750 prompt tokens/s,
against GLM's 4.3 s / 7,500 on the same matrix); per-request decode matches the
short-prompt TPOT at c1 and degrades only in the c4 case, where four 32k
decodes share the budget.

Files: `manifest.json`, `server-info.json`, `ctx/`, `ctx-32000/`, `short/`,
charts (`concurrency.png`, `context.png` + svg) and
`tables.md`. `run.yaml` holds the metadata. The chart y ranges were pinned
(`--ylim ttft_p50=0.1,100 --ylim output_tps=5,3000`) because the auto log-scale
ticks escaped the figure with this data.
