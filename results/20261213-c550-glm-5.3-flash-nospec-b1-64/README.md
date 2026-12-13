# GLM-5.3-Flash, no speculation, batch 1 to 64

2026-12-13, 8 x C550, SGLang 0.5.21.

Server settings (from `server-info.json`): `served_model_name` glm53-nospec, `tp_size` 8, `ep_size` 1, `mem_fraction_static` 0.76, `max_running_requests` 64, `context_length` 262144, `kv_cache_dtype` int8, `speculative_algorithm` None, `speculative_num_steps` None, `speculative_num_draft_tokens` None, `hicache_ratio` 7.0, `hicache_storage_backend` dynamic.

Measured with `lib/bench_matrix.py` (manifest.json): `--output /root/deepseek-w8a8/results/20261213-glm53-nospec-b1-64 --short-levels 1,2,4,8,16,32,64 --context-source rfc9293.txt --context-targets 32000 --context-levels 1,2,4 --context-requests 4`.

| Clients | Requests | Output tok/s | TTFT p50 (s) | TPOT p50 (ms) | Latency p50 (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 58.2 | 0.20 | 16.2 | 8.5 |
| 2 | 16 | 107.7 | 0.20 | 18.1 | 9.5 |
| 4 | 16 | 189.7 | 0.25 | 20.6 | 10.8 |
| 8 | 16 | 323.4 | 0.50 | 23.5 | 12.7 |
| 16 | 32 | 480.7 | 1.02 | 30.7 | 17.0 |
| 32 | 64 | 769.7 | 0.74 | 39.8 | 21.3 |
| 64 | 128 | 1,103.7 | 1.33 | 55.1 | 29.7 |

Part of the 13 December 2026 comparison of speculative decoding modes on the standard GLM-5.3-Flash deployment; see [20261213-c550-glm-5.3-flash-spec-compare-4way](../20261213-c550-glm-5.3-flash-spec-compare-4way/README.md).

Files: `manifest.json`, `server-info.json`, `ctx-32000/`, `ctx/`, `short/`. `run.yaml` holds the metadata.
