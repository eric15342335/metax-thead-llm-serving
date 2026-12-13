# GLM-5.3-Flash, DSpark gamma 8, coding traffic

2026-12-13, 8 x C550, SGLang 0.5.21.

Server settings (from `server-info.json`): `served_model_name` glm53-dspark-g8, `tp_size` 8, `ep_size` 1, `mem_fraction_static` 0.78, `max_running_requests` 64, `context_length` 262144, `kv_cache_dtype` int8, `speculative_algorithm` DSPARK, `speculative_num_steps` 1, `speculative_num_draft_tokens` 9, `hicache_ratio` 7.0, `hicache_storage_backend` dynamic.

Measured with `lib/bench_matrix.py` (manifest.json): `--output /root/deepseek-w8a8/results/20261213-glm53-dspark-g8-coding --short-levels 1,2,4,8,16,32,64 --short-profile coding --short-max-output 512`.

| Clients | Requests | Output tok/s | TTFT p50 (s) | TPOT p50 (ms) | Latency p50 (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 62.0 | 0.22 | 15.6 | 8.6 |
| 2 | 16 | 106.6 | 0.22 | 17.5 | 9.1 |
| 4 | 16 | 163.6 | 0.23 | 24.5 | 12.9 |
| 8 | 16 | 236.6 | 0.32 | 29.5 | 15.5 |
| 16 | 32 | 299.7 | 0.38 | 46.6 | 24.5 |
| 32 | 64 | 376.3 | 0.49 | 75.8 | 39.4 |
| 64 | 128 | 435.4 | 1.13 | 127.1 | 66.4 |

Part of the 13 December 2026 comparison of speculative decoding modes on the standard GLM-5.3-Flash deployment; see [20261213-c550-glm-5.3-flash-spec-compare-4way](../20261213-c550-glm-5.3-flash-spec-compare-4way/README.md).

Files: `manifest.json`, `server-info.json`, `short/`. `run.yaml` holds the metadata.
