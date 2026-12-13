# GLM-5.3-Flash, DFlash2 draft, batch 1 to 64

2026-12-13, 8 x C550, SGLang 0.5.21.

Server settings (from `server-info.json`): `served_model_name` dflash2-64-082, `tp_size` 8, `ep_size` 1, `mem_fraction_static` 0.82, `max_running_requests` 64, `context_length` 262144, `kv_cache_dtype` int8, `speculative_algorithm` DFLASH, `speculative_num_steps` 1, `speculative_num_draft_tokens` 8, `hicache_ratio` 7.0, `hicache_storage_backend` dynamic.

Measured with `lib/bench_matrix.py` (manifest.json): `--output /root/deepseek-w8a8/results/20261213-glm53-dflash2-b1-64-082 --short-levels 1,2,4,8,16,32,64 --context-source /root/deepseek-w8a8/scripts/rfc9293.txt --context-targets 32000 --context-levels 1,2,4 --context-requests 4`.

| Clients | Requests | Output tok/s | TTFT p50 (s) | TPOT p50 (ms) | Latency p50 (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 92.1 | 0.21 | 10.3 | 5.5 |
| 2 | 16 | 140.5 | 0.21 | 13.6 | 7.1 |
| 4 | 16 | 222.8 | 0.22 | 17.1 | 9.0 |
| 8 | 16 | 328.8 | 0.30 | 22.7 | 11.8 |
| 16 | 32 | 436.0 | 0.37 | 34.6 | 18.0 |
| 32 | 64 | 544.9 | 0.46 | 55.1 | 28.5 |
| 64 | 128 | 613.5 | 0.62 | 93.1 | 48.6 |

Part of the 13 December 2026 comparison of speculative decoding modes on the standard GLM-5.3-Flash deployment; see [20261213-c550-glm-5.3-flash-spec-compare-4way](../20261213-c550-glm-5.3-flash-spec-compare-4way/README.md).

Files: `manifest.json`, `server-info.json`, `ctx-32000/`, `ctx/`, `short/`. `run.yaml` holds the metadata.
