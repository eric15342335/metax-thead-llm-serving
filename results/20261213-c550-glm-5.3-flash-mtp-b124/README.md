# GLM-5.3-Flash, MTP adaptive, batch 1 to 4 repeat

2026-12-13, 8 x C550, SGLang 0.5.21.

Server settings (from `server-info.json`): `served_model_name` glm53-mtp, `tp_size` 8, `ep_size` 1, `mem_fraction_static` 0.76, `max_running_requests` 4, `context_length` 262144, `kv_cache_dtype` int8, `speculative_algorithm` EAGLE, `speculative_num_steps` 3, `speculative_num_draft_tokens` 4, `hicache_ratio` 7.0, `hicache_storage_backend` dynamic.

Measured with `lib/bench_matrix.py` (manifest.json): `--output /root/deepseek-w8a8/results/20261213-glm53-mtp-b124 --short-levels 1,2,4 --context-source rfc9293.txt --context-targets 32000 --context-levels 1,2,4 --context-requests 4`.

| Clients | Requests | Output tok/s | TTFT p50 (s) | TPOT p50 (ms) | Latency p50 (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 79.6 | 0.21 | 11.4 | 6.0 |
| 2 | 16 | 145.2 | 0.21 | 12.5 | 6.7 |
| 4 | 16 | 232.3 | 0.27 | 15.9 | 8.5 |

Part of the 13 December 2026 comparison of speculative decoding modes on the standard GLM-5.3-Flash deployment; see [20261213-c550-glm-5.3-flash-spec-compare-4way](../20261213-c550-glm-5.3-flash-spec-compare-4way/README.md).

Files: `manifest.json`, `server-info.json`, `ctx-32000/`, `ctx/`, `short/`. `run.yaml` holds the metadata.
