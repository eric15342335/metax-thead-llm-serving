# GLM-5.3-Flash, DFlash2 draft, coding traffic

2026-12-13, 8 x C550, SGLang 0.5.21.

Server settings (from `server-info.json`): `served_model_name` dflash2, `tp_size` 8, `ep_size` 1, `mem_fraction_static` 0.82, `max_running_requests` 64, `context_length` 262144, `kv_cache_dtype` int8, `speculative_algorithm` DFLASH, `speculative_num_steps` 1, `speculative_num_draft_tokens` 8, `hicache_ratio` 7.0, `hicache_storage_backend` dynamic.

Measured with `lib/bench_matrix.py` (manifest.json): `--output /root/deepseek-w8a8/results/20261213-glm53-dflash2-coding --short-levels 1,2,4,8,16,32,64 --short-profile coding --short-max-output 512`.

| Clients | Requests | Output tok/s | TTFT p50 (s) | TPOT p50 (ms) | Latency p50 (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 129.2 | 0.21 | 7.0 | 4.0 |
| 2 | 16 | 206.3 | 0.21 | 8.1 | 4.6 |
| 4 | 16 | 295.4 | 0.23 | 11.5 | 6.2 |
| 8 | 16 | 444.8 | 0.33 | 15.7 | 8.4 |
| 16 | 32 | 551.4 | 0.38 | 23.5 | 12.4 |
| 32 | 64 | 702.0 | 0.50 | 36.5 | 19.0 |
| 64 | 128 | 848.1 | 0.82 | 62.3 | 32.7 |

Part of the 13 December 2026 comparison of speculative decoding modes on the standard GLM-5.3-Flash deployment; see [20261213-c550-glm-5.3-flash-spec-compare-4way](../20261213-c550-glm-5.3-flash-spec-compare-4way/README.md).

Files: `manifest.json`, `server-info.json`, `short/`. `run.yaml` holds the metadata.
