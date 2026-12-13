# Qwen3.8-Flash-Next on C550, SGLang, speculation off

2026-12-11, unknown number of x C550, SGLang 0.5.21.

Measured with `lib/bench_matrix.py` (manifest.json): `--output /root/qwen38/bench-sglang-spec0 --short-levels 1,2,4,8,16,32,64 --short-waves 2 --short-min-requests 8 --short-max-output 256`.

| Clients | Requests | Output tok/s | TTFT p50 (s) | TPOT p50 (ms) | Latency p50 (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8 | 55.1 | 0.20 | 12.7 | 3.5 |
| 2 | 8 | 123.7 | 0.29 | 13.8 | 3.9 |
| 4 | 8 | 220.8 | 0.49 | 15.9 | 4.6 |
| 8 | 16 | 387.1 | 0.60 | 18.1 | 5.3 |
| 16 | 32 | 613.4 | 0.63 | 22.5 | 6.7 |
| 32 | 64 | 1,160.1 | 0.67 | 24.7 | 7.1 |
| 64 | 128 | 1,749.7 | 0.75 | 33.4 | 9.3 |

Files: `manifest.json`, `short/`. `run.yaml` holds the metadata.
