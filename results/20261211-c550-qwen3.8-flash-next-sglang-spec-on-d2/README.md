# Qwen3.8-Flash-Next on C550, SGLang, speculation on, 2 draft steps

2026-12-11, unknown number of x C550, SGLang 0.5.21.

Measured with `lib/bench_matrix.py` (manifest.json): `--output /root/qwen38/bench-sglang-spec1-d2 --short-levels 1,2,4,8,16,32,64 --short-waves 2 --short-min-requests 8 --short-max-output 256`.

| Clients | Requests | Output tok/s | TTFT p50 (s) | TPOT p50 (ms) | Latency p50 (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8 | 78.6 | 0.23 | 11.7 | 3.2 |
| 2 | 8 | 126.8 | 0.25 | 14.7 | 4.0 |
| 4 | 8 | 211.4 | 0.44 | 16.9 | 4.7 |
| 8 | 16 | 351.7 | 0.45 | 19.8 | 5.7 |
| 16 | 32 | 606.5 | 0.53 | 23.8 | 6.6 |
| 32 | 64 | 851.4 | 0.64 | 34.2 | 9.2 |
| 64 | 128 | 1,284.0 | 0.72 | 46.6 | 12.4 |

Files: `concurrency.png`, `concurrency.svg`, `manifest.json`, `tables.md`, `short/`. `run.yaml` holds the metadata.
