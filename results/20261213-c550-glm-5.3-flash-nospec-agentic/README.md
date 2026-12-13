# GLM-5.3-Flash, no speculation, agentic traffic

2026-12-13, 8 x C550, SGLang 0.5.21.

Server settings (from `server-info.json`): `served_model_name` nospec, `tp_size` 8, `ep_size` 1, `mem_fraction_static` 0.76, `max_running_requests` 64, `context_length` 262144, `kv_cache_dtype` int8, `speculative_algorithm` None, `speculative_num_steps` None, `speculative_num_draft_tokens` None, `hicache_ratio` 7.0, `hicache_storage_backend` dynamic.

Measured with `lib/bench_matrix.py` (manifest.json): `--output /root/deepseek-w8a8/results/20261213-glm53-nospec-agentic --short-levels 1,2,4,8,16,32,64 --short-profile agentic --short-max-output 96`.

| Clients | Requests | Output tok/s | TTFT p50 (s) | TPOT p50 (ms) | Latency p50 (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 54.3 | 0.18 | 16.1 | 1.7 |
| 2 | 16 | 89.9 | 0.20 | 19.0 | 2.1 |
| 4 | 16 | 151.7 | 0.20 | 22.3 | 2.3 |
| 8 | 16 | 260.6 | 0.28 | 25.2 | 2.5 |
| 16 | 32 | 408.5 | 0.38 | 34.5 | 3.4 |
| 32 | 64 | 559.0 | 0.45 | 50.3 | 4.6 |
| 64 | 128 | 907.3 | 0.61 | 64.0 | 6.1 |

Part of the 13 December 2026 comparison of speculative decoding modes on the standard GLM-5.3-Flash deployment; see [20261213-c550-glm-5.3-flash-spec-compare-4way](../20261213-c550-glm-5.3-flash-spec-compare-4way/README.md).

Files: `manifest.json`, `server-info.json`, `short/`. `run.yaml` holds the metadata.
