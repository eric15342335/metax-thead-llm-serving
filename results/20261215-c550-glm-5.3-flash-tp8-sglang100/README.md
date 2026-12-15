# GLM-5.3-Flash TP8 benchmark on SGLang 1.0.0

2026-12-15, 8 x C550, SGLang 1.0.0.

Server settings (from `server-info.json`): `served_model_name` glm-5.3-flash-w8a8-int8-v2, `tp_size` 8, `ep_size` 1, `mem_fraction_static` 0.74, `max_running_requests` 128, `context_length` 262144, `kv_cache_dtype` bfloat16, `speculative_algorithm` None, HiCache is off in this run (`enable_hierarchical_cache` false, `hicache_size` 0; `hicache_ratio` 2.0 is only the unused default), `hicache_storage_backend` None, `chunked_prefill_size` 4096, `max_prefill_tokens` 16384, `page_size` 256, `attention_backend` dsa. Weights served from the RAM copy under `/root/deepseek-w8a8/`.

Measured with `lib/bench_matrix.py` (manifest.json): `--output /root/deepseek-w8a8/results/20261215-c550-glm-5.3-flash-tp8-sglang100 --short-levels 1,2,4,8,16,32,64 --context-source rfc9293.txt --context-targets 32000 --context-levels 1,2,4 --context-requests 4`. Reasoning effort low, temperature 1.0, seed 42, 2 waves per level with at least 16 requests.

## Short prompts, 512-token answers

Every request hit the 512-token cap, so these runs measure decode of reasoning text. Per-client tok/s is aggregate output divided by concurrent clients.

| Clients | Requests | Output tok/s | Per client | TTFT p50 (s) | TPOT p50 (ms) | Latency p50 (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 53.8 | 53.8 | 0.06 | 18.2 | 9.3 |
| 2 | 16 | 94.9 | 47.5 | 0.09 | 19.9 | 10.3 |
| 4 | 16 | 181.0 | 45.3 | 0.11 | 21.9 | 11.3 |
| 8 | 16 | 338.7 | 42.3 | 0.13 | 23.5 | 12.1 |
| 16 | 32 | 552.8 | 34.6 | 0.42 | 28.2 | 14.8 |
| 32 | 64 | 963.6 | 30.1 | 0.31 | 32.5 | 17.0 |
| 64 | 128 | 979.3 | 15.3 | 17.45 | 33.6 | 32.0 |

Throughput saturates near 980 tok/s at 32 to 64 clients, with the server's 128-request cap reached at c64. TPOT stays well under the 13 December 0.5.21 run's 55.1 ms at c64 (33.6 ms here), but the c64 TTFT p50 of 17.45 s is far above the old profile's 1.33 s: admitting all 128 requests at once queues their prefill behind the 4,096-token chunked-prefill budget. Single-client decode is 53.8 tok/s, within 8% of the 0.5.21 no-speculation run (58.2 tok/s).

## Long prompts, 32,010-token prompts, 256-token answers

Prompts are RFC 9293 text with three planted retrieval records, measured with the server's tokenizer (32,010 prompt tokens each). Four requests per case.

| Clients | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | Per-request tok/s | Latency p50 (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4.27 | 4.29 | 20.5 | 11.2 | 5.6 |
| 2 | 6.74 | 8.64 | 49.8 | 6.6 | 10.0 |
| 4 | 11.15 | 16.27 | 107.3 | 3.8 | 18.5 |

32k-token prefill takes 4.3 s for one client (about 7,500 prompt tokens/s). The numbers track the 13 December 0.5.21 run closely (11.9/13.8/14.4 aggregate tok/s there against 11.2/13.2/15.1 here); prefill throughput is unchanged, and per-request decode at c4 is somewhat faster (TPOT 107 ms versus 132 ms).

Context: on SGLang 0.5.21 three days earlier with the same workload, single-client decode was 58.2 tok/s without speculation and 83.6 tok/s with MTP (`results/20261213-c550-glm-5.3-flash-nospec-b1-64`, `results/20261213-c550-glm-5.3-flash-mtp-b1-64`); speculative decoding is currently off on the 1.0.0 deployment because the wheel's draft worker does not import (see `server.env`, `SPEC=0`).

Files: `manifest.json`, `server-info.json`, `ctx/`, `ctx-32000/`, `short/`, `telemetry.log`. `run.yaml` holds the metadata.
