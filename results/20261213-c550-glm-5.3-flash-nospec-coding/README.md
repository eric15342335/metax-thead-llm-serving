# GLM-5.3-Flash, no speculation, coding traffic

2026-12-13, 8 x C550, SGLang 0.5.21.

Server settings (from `server-info.json`): `served_model_name` nospec, `tp_size` 8, `ep_size` 1, `mem_fraction_static` 0.76, `max_running_requests` 64, `context_length` 262144, `kv_cache_dtype` int8, `speculative_algorithm` None, `speculative_num_steps` None, `speculative_num_draft_tokens` None, `hicache_ratio` 7.0, `hicache_storage_backend` dynamic.

Measured with `lib/bench_matrix.py` (manifest.json): `--output /root/deepseek-w8a8/results/20261213-glm53-nospec-coding --short-levels 1,2,4,8,16,32,64 --short-profile coding --short-max-output 512`.

| Clients | Requests | Output tok/s | TTFT p50 (s) | TPOT p50 (ms) | Latency p50 (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 58.1 | 0.20 | 16.2 | 8.5 |
| 2 | 16 | 107.0 | 0.23 | 18.1 | 9.5 |
| 4 | 16 | 188.6 | 0.23 | 20.7 | 10.8 |
| 8 | 16 | 326.7 | 0.30 | 23.9 | 12.5 |
| 16 | 32 | 497.5 | 0.58 | 31.0 | 16.5 |
| 32 | 64 | 766.6 | 0.52 | 40.8 | 21.4 |
| 64 | 128 | 1,109.9 | 0.75 | 56.3 | 29.5 |

Part of the 13 December 2026 comparison of speculative decoding modes on the standard GLM-5.3-Flash deployment; see [20261213-c550-glm-5.3-flash-spec-compare-4way](../20261213-c550-glm-5.3-flash-spec-compare-4way/README.md).

Files: `manifest.json`, `server-info.json`, `short/`. `run.yaml` holds the metadata.
