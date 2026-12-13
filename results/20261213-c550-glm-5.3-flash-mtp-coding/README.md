# GLM-5.3-Flash, MTP adaptive, coding traffic

2026-12-13, 8 x C550, SGLang 0.5.21.

Server settings (from `server-info.json`): `served_model_name` mtp, `tp_size` 8, `ep_size` 1, `mem_fraction_static` 0.76, `max_running_requests` 64, `context_length` 262144, `kv_cache_dtype` int8, `speculative_algorithm` EAGLE, `speculative_num_steps` 3, `speculative_num_draft_tokens` 4, `hicache_ratio` 7.0, `hicache_storage_backend` dynamic.

Measured with `lib/bench_matrix.py` (manifest.json): `--output /root/deepseek-w8a8/results/20261213-glm53-mtp-coding --short-levels 1,2,4,8,16,32,64 --short-profile coding --short-max-output 512`.

| Clients | Requests | Output tok/s | TTFT p50 (s) | TPOT p50 (ms) | Latency p50 (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 99.2 | 0.22 | 8.7 | 4.8 |
| 2 | 16 | 170.8 | 0.21 | 10.4 | 5.5 |
| 4 | 16 | 263.7 | 0.22 | 12.9 | 6.8 |
| 8 | 16 | 402.3 | 0.31 | 17.4 | 9.3 |
| 16 | 32 | 599.3 | 0.55 | 23.5 | 12.4 |
| 32 | 64 | 805.0 | 0.40 | 35.3 | 18.5 |
| 64 | 128 | 1,021.0 | 0.83 | 56.9 | 29.5 |

Part of the 13 December 2026 comparison of speculative decoding modes on the standard GLM-5.3-Flash deployment; see [20261213-c550-glm-5.3-flash-spec-compare-4way](../20261213-c550-glm-5.3-flash-spec-compare-4way/README.md).

Files: `manifest.json`, `server-info.json`, `short/`. `run.yaml` holds the metadata.
