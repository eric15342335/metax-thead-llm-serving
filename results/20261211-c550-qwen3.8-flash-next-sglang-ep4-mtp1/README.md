# Qwen3.8-Flash-Next on C550, SGLang EP4, MTP 1 step

2026-12-11, 4 x C550, SGLang 0.5.21.

Measured with `lib/bench_matrix.py` (manifest.json): `--output /root/qwen38/results/20261211-c550-sglang-ep4-mtp1 --short-levels 1,2,4,8,16,32,64 --short-waves 2 --short-min-requests 8 --short-max-output 256 --context-targets `.

| Clients | Requests | Output tok/s | TTFT p50 (s) | TPOT p50 (ms) | Latency p50 (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8 | 64.5 | 0.24 | 14.3 | 3.9 |
| 2 | 8 | 112.8 | 0.26 | 16.9 | 4.6 |
| 4 | 8 | 205.3 | 0.37 | 18.0 | 4.9 |
| 8 | 16 | 322.6 | 0.40 | 23.2 | 6.3 |
| 16 | 32 | 546.1 | 0.43 | 26.6 | 7.3 |
| 32 | 64 | 809.8 | 0.62 | 36.8 | 9.8 |
| 64 | 128 | 1,074.6 | 0.80 | 55.8 | 14.8 |

Files: `concurrency.png`, `concurrency.svg`, `manifest.json`, `tables.md`, `short/`. `run.yaml` holds the metadata.
