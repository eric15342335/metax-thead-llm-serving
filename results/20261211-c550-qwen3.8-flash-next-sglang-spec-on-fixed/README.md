# Qwen3.8-Flash-Next on C550, SGLang, speculation on, fixed steps

2026-12-11, unknown number of x C550, SGLang 0.5.21.

Measured with `lib/bench_matrix.py` (manifest.json): `--output /root/qwen38/bench-sglang-spec1-fixed --short-levels 1,2,4,8,16,32,64 --short-waves 2 --short-min-requests 8 --short-max-output 256`.

| Clients | Requests | Output tok/s | TTFT p50 (s) | TPOT p50 (ms) | Latency p50 (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8 | 73.2 | 0.22 | 13.1 | 3.6 |
| 2 | 8 | 120.2 | 0.24 | 15.2 | 4.2 |
| 4 | 8 | 189.3 | 0.34 | 18.7 | 5.1 |
| 8 | 16 | 333.5 | 0.35 | 21.8 | 5.9 |
| 16 | 32 | 494.6 | 0.55 | 28.8 | 7.9 |
| 32 | 64 | 720.8 | 0.64 | 40.1 | 10.6 |
| 64 | 128 | 972.9 | 0.74 | 60.3 | 16.1 |

Files: `concurrency.png`, `concurrency.svg`, `manifest.json`, `tables.md`, `short/`. `run.yaml` holds the metadata.
