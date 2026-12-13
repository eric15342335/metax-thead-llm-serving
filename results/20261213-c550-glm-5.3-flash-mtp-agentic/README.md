# GLM-5.3-Flash, MTP adaptive, agentic traffic

2026-12-13, 8 x C550, SGLang 0.5.21.

Server settings (from `server-info.json`): `served_model_name` mtp, `tp_size` 8, `ep_size` 1, `mem_fraction_static` 0.76, `max_running_requests` 64, `context_length` 262144, `kv_cache_dtype` int8, `speculative_algorithm` EAGLE, `speculative_num_steps` 3, `speculative_num_draft_tokens` 4, `hicache_ratio` 7.0, `hicache_storage_backend` dynamic.

Measured with `lib/bench_matrix.py` (manifest.json): `--output /root/deepseek-w8a8/results/20261213-glm53-mtp-agentic --short-levels 1,2,4,8,16,32,64 --short-profile agentic --short-max-output 96`.

| Clients | Requests | Output tok/s | TTFT p50 (s) | TPOT p50 (ms) | Latency p50 (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 75.0 | 0.20 | 10.6 | 1.2 |
| 2 | 16 | 117.1 | 0.22 | 14.5 | 1.6 |
| 4 | 16 | 181.0 | 0.26 | 18.5 | 2.1 |
| 8 | 16 | 235.8 | 0.37 | 25.2 | 2.5 |
| 16 | 32 | 401.9 | 0.41 | 31.9 | 3.3 |
| 32 | 64 | 522.7 | 0.48 | 50.5 | 5.0 |
| 64 | 128 | 764.3 | 0.68 | 71.2 | 7.2 |

Part of the 13 December 2026 comparison of speculative decoding modes on the standard GLM-5.3-Flash deployment; see [20261213-c550-glm-5.3-flash-spec-compare-4way](../20261213-c550-glm-5.3-flash-spec-compare-4way/README.md).

Files: `manifest.json`, `server-info.json`, `short/`. `run.yaml` holds the metadata.
