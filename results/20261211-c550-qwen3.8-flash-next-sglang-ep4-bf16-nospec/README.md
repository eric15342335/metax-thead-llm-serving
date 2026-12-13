# Qwen3.8-Flash-Next on C550, SGLang EP4 BF16, no speculation

2026-12-11, 4 x C550, SGLang 0.5.21.

Measured with `lib/bench_matrix.py` (manifest.json): `--output /root/qwen38/results/20261211-c550-sglang-ep4-bf16-nospec --short-levels 1,2,4,8,16,32,64 --short-waves 2 --short-min-requests 8 --short-max-output 256 --context-targets `.

| Clients | Requests | Output tok/s | TTFT p50 (s) | TPOT p50 (ms) | Latency p50 (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8 | 57.0 | 0.23 | 16.7 | 4.5 |
| 2 | 8 | 106.9 | 0.24 | 17.6 | 4.7 |
| 4 | 8 | 192.6 | 0.34 | 19.5 | 5.3 |
| 8 | 16 | 351.0 | 0.37 | 21.4 | 5.8 |
| 16 | 32 | 580.9 | 0.47 | 25.7 | 7.0 |
| 32 | 64 | 1,054.3 | 0.53 | 28.3 | 7.8 |
| 64 | 128 | 1,589.0 | 0.61 | 37.7 | 10.3 |

Files: `manifest.json`, `tables.md`, `short/`. `run.yaml` holds the metadata.
