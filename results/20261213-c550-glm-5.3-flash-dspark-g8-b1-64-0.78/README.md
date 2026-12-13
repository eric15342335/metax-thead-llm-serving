# GLM-5.3-Flash, DSpark gamma 8, batch 1 to 64

2026-12-13, 8 x C550, SGLang 0.5.21.

Server settings (from `server-info.json`): `served_model_name` glm53-dspark-g8, `tp_size` 8, `ep_size` 1, `mem_fraction_static` 0.78, `max_running_requests` 64, `context_length` 262144, `kv_cache_dtype` int8, `speculative_algorithm` DSPARK, `speculative_num_steps` 1, `speculative_num_draft_tokens` 9, `hicache_ratio` 7.0, `hicache_storage_backend` dynamic.

Measured with `lib/bench_matrix.py` (manifest.json): `--output /root/deepseek-w8a8/results/20261213-glm53-dspark-g8-b1-64-0.78 --short-levels 1,2,4,8,16,32,64 --context-source /root/deepseek-w8a8/scripts/rfc9293.txt --context-targets 32000 --context-levels 1,2,4 --context-requests 4`.

| Clients | Requests | Output tok/s | TTFT p50 (s) | TPOT p50 (ms) | Latency p50 (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 55.2 | 0.22 | 17.0 | 9.0 |
| 2 | 16 | 93.4 | 0.22 | 21.0 | 11.0 |
| 4 | 16 | 143.2 | 0.23 | 26.1 | 13.8 |
| 8 | 16 | 208.6 | 0.35 | 36.0 | 19.3 |
| 16 | 32 | 268.3 | 0.52 | 55.6 | 29.2 |
| 32 | 64 | 347.4 | 0.64 | 86.3 | 45.0 |
| 64 | 128 | 370.7 | 1.67 | 152.0 | 79.5 |

Part of the 13 December 2026 comparison of speculative decoding modes on the standard GLM-5.3-Flash deployment; see [20261213-c550-glm-5.3-flash-spec-compare-4way](../20261213-c550-glm-5.3-flash-spec-compare-4way/README.md).

Files: `manifest.json`, `server-info.json`, `ctx-32000/`, `ctx/`, `short/`. `run.yaml` holds the metadata.
