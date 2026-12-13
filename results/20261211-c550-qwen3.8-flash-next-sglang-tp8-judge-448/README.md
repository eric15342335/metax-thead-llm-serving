# Qwen3.8-Flash-Next on C550, SGLang TP8, 448-request judge run

2026-12-11, 8 x C550, SGLang 0.5.21.

Measured with `lib/bench_matrix.py` (manifest.json): `--output /root/qwen38/results/20261211-c550-sglang-tp8-judge-448 --short-levels 200,448 --short-waves 1 --short-min-requests 200 --short-max-output 256 --context-targets `.

| Clients | Requests | Output tok/s | TTFT p50 (s) | TPOT p50 (ms) | Latency p50 (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 200 | 200 | 2,882.0 | 1.69 | 62.4 | 17.6 |
| 448 | 448 | 3,584.1 | 2.22 | 115.7 | 31.7 |

Files: `manifest.json`, `short/`. `run.yaml` holds the metadata.
