# GLM-5.3-Flash, DSpark gamma 8, agentic traffic

2026-12-13, 8 x C550, SGLang 0.5.21.

Server settings (from `server-info.json`): `served_model_name` glm53-dspark-g8, `tp_size` 8, `ep_size` 1, `mem_fraction_static` 0.78, `max_running_requests` 64, `context_length` 262144, `kv_cache_dtype` int8, `speculative_algorithm` DSPARK, `speculative_num_steps` 1, `speculative_num_draft_tokens` 9, `hicache_ratio` 7.0, `hicache_storage_backend` dynamic.

Measured with `lib/bench_matrix.py` (manifest.json): `--output /root/deepseek-w8a8/results/20261213-glm53-dspark-g8-agentic --short-levels 1,2,4,8,16,32,64 --short-profile agentic --short-max-output 96`.

| Clients | Requests | Output tok/s | TTFT p50 (s) | TPOT p50 (ms) | Latency p50 (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 44.1 | 0.21 | 20.2 | 2.0 |
| 2 | 16 | 67.3 | 0.24 | 26.4 | 2.7 |
| 4 | 16 | 99.7 | 0.38 | 34.1 | 3.5 |
| 8 | 16 | 159.8 | 0.34 | 44.6 | 4.5 |
| 16 | 32 | 183.2 | 0.44 | 78.4 | 7.9 |
| 32 | 64 | 235.1 | 0.50 | 117.8 | 11.1 |
| 64 | 128 | 300.1 | 0.77 | 185.3 | 17.9 |

Part of the 13 December 2026 comparison of speculative decoding modes on the standard GLM-5.3-Flash deployment; see [20261213-c550-glm-5.3-flash-spec-compare-4way](../20261213-c550-glm-5.3-flash-spec-compare-4way/README.md).

Files: `manifest.json`, `server-info.json`, `short/`. `run.yaml` holds the metadata.
