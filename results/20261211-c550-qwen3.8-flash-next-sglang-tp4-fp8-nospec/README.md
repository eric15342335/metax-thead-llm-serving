# Qwen3.8-Flash-Next on C550, SGLang TP4 FP8, no speculation

2026-12-11, 4 x C550, SGLang 0.5.21.

Measured with `lib/bench_matrix.py` (manifest.json): `--output /root/qwen38/results/20261211-c550-sglang-tp4-fp8-nospec --short-levels 1,2,4,8,16,32,64 --short-waves 2 --short-min-requests 8 --short-max-output 256 --context-targets `.

| Clients | Requests | Output tok/s | TTFT p50 (s) | TPOT p50 (ms) | Latency p50 (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8 | 72.2 | 0.22 | 13.0 | 3.5 |
| 2 | 8 | 130.4 | 0.25 | 14.3 | 3.9 |
| 4 | 8 | 226.0 | 0.34 | 16.4 | 4.5 |
| 8 | 16 | 389.6 | 0.48 | 18.8 | 5.3 |
| 16 | 32 | 635.5 | 0.48 | 23.3 | 6.4 |
| 32 | 64 | 1,151.9 | 0.53 | 25.8 | 7.1 |
| 64 | 128 | 1,700.7 | 0.62 | 35.0 | 9.6 |

Files: `concurrency.png`, `concurrency.svg`, `manifest.json`, `tables.md`, `short/`. `run.yaml` holds the metadata.
