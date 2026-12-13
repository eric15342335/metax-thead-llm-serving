# GLM-5.3-Flash, DFlash2 draft capped at 32

2026-12-13, 8 x C550, SGLang 0.5.21.

Server settings (from `server-info.json`): `served_model_name` glm53-dflash2, `tp_size` 8, `ep_size` 1, `mem_fraction_static` 0.76, `max_running_requests` 32, `context_length` 262144, `kv_cache_dtype` int8, `speculative_algorithm` DFLASH, `speculative_num_steps` 1, `speculative_num_draft_tokens` 8, `hicache_ratio` 7.0, `hicache_storage_backend` dynamic.

Measured with `lib/bench_matrix.py` (manifest.json): `--output /root/deepseek-w8a8/results/20261213-glm53-dflash2-cap32 --short-levels 1,2,4,8,16,32 --context-source rfc9293.txt --context-targets 32000 --context-levels 1,2,4 --context-requests 4`.

| Clients | Requests | Output tok/s | TTFT p50 (s) | TPOT p50 (ms) | Latency p50 (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 85.2 | 0.21 | 10.9 | 5.9 |
| 2 | 16 | 147.4 | 0.22 | 13.1 | 7.0 |
| 4 | 16 | 218.9 | 0.23 | 17.2 | 9.1 |
| 8 | 16 | 320.4 | 0.31 | 22.4 | 12.0 |
| 16 | 32 | 414.1 | 1.00 | 35.9 | 19.0 |
| 32 | 64 | 550.2 | 0.91 | 53.4 | 28.2 |

Part of the 13 December 2026 comparison of speculative decoding modes on the standard GLM-5.3-Flash deployment; see [20261213-c550-glm-5.3-flash-spec-compare-4way](../20261213-c550-glm-5.3-flash-spec-compare-4way/README.md).

Files: `manifest.json`, `server-info.json`, `ctx-32000/`, `ctx/`, `short/`. `run.yaml` holds the metadata.
