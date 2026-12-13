# GLM-5.3-Flash, DFlash2 draft, agentic traffic

2026-12-13, 8 x C550, SGLang 0.5.21.

Server settings (from `server-info.json`): `served_model_name` dflash2, `tp_size` 8, `ep_size` 1, `mem_fraction_static` 0.82, `max_running_requests` 64, `context_length` 262144, `kv_cache_dtype` int8, `speculative_algorithm` DFLASH, `speculative_num_steps` 1, `speculative_num_draft_tokens` 8, `hicache_ratio` 7.0, `hicache_storage_backend` dynamic.

Measured with `lib/bench_matrix.py` (manifest.json): `--output /root/deepseek-w8a8/results/20261213-glm53-dflash2-agentic --short-levels 1,2,4,8,16,32,64 --short-profile agentic --short-max-output 96`.

| Clients | Requests | Output tok/s | TTFT p50 (s) | TPOT p50 (ms) | Latency p50 (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 80.1 | 0.21 | 9.5 | 1.0 |
| 2 | 16 | 121.4 | 0.23 | 12.5 | 1.3 |
| 4 | 16 | 182.8 | 0.25 | 17.7 | 1.9 |
| 8 | 16 | 258.0 | 0.37 | 25.1 | 2.7 |
| 16 | 32 | 356.1 | 0.37 | 37.2 | 3.8 |
| 32 | 64 | 420.1 | 0.48 | 61.4 | 6.0 |
| 64 | 128 | 613.2 | 0.66 | 87.8 | 8.8 |

Part of the 13 December 2026 comparison of speculative decoding modes on the standard GLM-5.3-Flash deployment; see [20261213-c550-glm-5.3-flash-spec-compare-4way](../20261213-c550-glm-5.3-flash-spec-compare-4way/README.md).

Files: `manifest.json`, `server-info.json`, `short/`. `run.yaml` holds the metadata.
