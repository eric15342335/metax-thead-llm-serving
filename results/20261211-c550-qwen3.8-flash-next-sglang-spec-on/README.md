# Qwen3.8-Flash-Next on C550, SGLang, speculation on

2026-12-11, unknown number of x C550, SGLang 0.5.21.

Measured with `lib/bench_matrix.py` (manifest.json): `--output /root/qwen38/bench-sglang-spec1 --short-levels 1,2,4,8,16,32,64 --short-waves 2 --short-min-requests 8 --short-max-output 256`.

| Clients | Requests | Output tok/s | TTFT p50 (s) | TPOT p50 (ms) | Latency p50 (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8 | 50.9 | 0.22 | 12.1 | 3.3 |
| 2 | 8 | 95.0 | 0.25 | 16.5 | 4.6 |
| 4 | 8 | 181.9 | 0.63 | 18.3 | 5.2 |
| 8 | 16 | 251.1 | 0.68 | 27.1 | 7.4 |
| 16 | 32 | 419.4 | 0.87 | 30.5 | 9.3 |
| 32 | 64 | 735.2 | 0.70 | 37.8 | 10.8 |
| 64 | 128 | 1,045.4 | 0.78 | 54.9 | 14.9 |

Files: `concurrency.png`, `concurrency.svg`, `manifest.json`, `tables.md`, `short/`. `run.yaml` holds the metadata.
