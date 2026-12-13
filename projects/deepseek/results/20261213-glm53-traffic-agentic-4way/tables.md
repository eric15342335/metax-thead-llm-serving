## Short prompts

| Run | Clients | Requests | Output tok/s | Req/s | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | TPOT p95 (ms) | Latency p50 (s) | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DFlash2 block 8 | 1 | 16 | 80 | 1.00 | 0.21 | 0.25 | 9.5 | 104.9 | 12.6 | 1.0 |  |
| DFlash2 block 8 | 2 | 16 | 121 | 1.51 | 0.23 | 0.34 | 12.5 | 80.0 | 21.9 | 1.3 |  |
| DFlash2 block 8 | 4 | 16 | 183 | 2.03 | 0.25 | 0.40 | 17.7 | 56.6 | 21.5 | 1.9 |  |
| DFlash2 block 8 | 8 | 16 | 258 | 2.82 | 0.37 | 0.42 | 25.1 | 39.9 | 32.4 | 2.7 |  |
| DFlash2 block 8 | 16 | 32 | 356 | 3.94 | 0.37 | 0.41 | 37.2 | 26.9 | 51.1 | 3.8 |  |
| DFlash2 block 8 | 32 | 64 | 420 | 4.95 | 0.48 | 0.62 | 61.4 | 16.3 | 85.5 | 6.0 |  |
| DFlash2 block 8 | 64 | 128 | 613 | 6.65 | 0.66 | 0.98 | 87.8 | 11.4 | 113.9 | 8.8 |  |
| DSpark gamma 8 | 1 | 16 | 44 | 0.56 | 0.21 | 0.25 | 20.2 | 49.4 | 23.2 | 2.0 |  |
| DSpark gamma 8 | 2 | 16 | 67 | 0.72 | 0.24 | 0.33 | 26.4 | 37.9 | 30.4 | 2.7 |  |
| DSpark gamma 8 | 4 | 16 | 100 | 1.12 | 0.38 | 0.46 | 34.1 | 29.3 | 41.4 | 3.5 |  |
| DSpark gamma 8 | 8 | 16 | 160 | 1.71 | 0.34 | 0.40 | 44.6 | 22.4 | 48.8 | 4.5 |  |
| DSpark gamma 8 | 16 | 32 | 183 | 2.00 | 0.44 | 0.58 | 78.4 | 12.8 | 90.7 | 7.9 |  |
| DSpark gamma 8 | 32 | 64 | 235 | 2.73 | 0.50 | 0.67 | 117.8 | 8.5 | 138.1 | 11.1 |  |
| DSpark gamma 8 | 64 | 128 | 300 | 3.32 | 0.77 | 1.68 | 185.3 | 5.4 | 217.5 | 17.9 |  |
| MTP adaptive | 1 | 16 | 75 | 0.84 | 0.20 | 0.25 | 10.6 | 93.9 | 13.1 | 1.2 |  |
| MTP adaptive | 2 | 16 | 117 | 1.28 | 0.22 | 0.35 | 14.5 | 69.1 | 16.1 | 1.6 |  |
| MTP adaptive | 4 | 16 | 181 | 1.96 | 0.26 | 0.43 | 18.5 | 54.0 | 22.0 | 2.1 |  |
| MTP adaptive | 8 | 16 | 236 | 2.98 | 0.37 | 0.43 | 25.2 | 39.7 | 33.5 | 2.5 |  |
| MTP adaptive | 16 | 32 | 402 | 4.58 | 0.41 | 0.55 | 31.9 | 31.3 | 41.0 | 3.3 |  |
| MTP adaptive | 32 | 64 | 523 | 6.00 | 0.48 | 0.58 | 50.5 | 19.8 | 70.4 | 5.0 |  |
| MTP adaptive | 64 | 128 | 764 | 8.26 | 0.68 | 0.71 | 71.2 | 14.1 | 93.7 | 7.2 |  |
| No speculation | 1 | 16 | 54 | 0.64 | 0.18 | 0.33 | 16.1 | 62.0 | 16.2 | 1.7 |  |
| No speculation | 2 | 16 | 90 | 1.03 | 0.20 | 0.43 | 19.0 | 52.6 | 19.9 | 2.1 |  |
| No speculation | 4 | 16 | 152 | 1.70 | 0.20 | 0.35 | 22.3 | 44.9 | 24.5 | 2.3 |  |
| No speculation | 8 | 16 | 261 | 3.01 | 0.28 | 0.35 | 25.2 | 39.7 | 26.8 | 2.5 |  |
| No speculation | 16 | 32 | 408 | 4.47 | 0.38 | 0.40 | 34.5 | 29.0 | 37.2 | 3.4 |  |
| No speculation | 32 | 64 | 559 | 6.36 | 0.45 | 0.47 | 50.3 | 19.9 | 56.3 | 4.6 |  |
| No speculation | 64 | 128 | 907 | 9.84 | 0.61 | 0.62 | 64.0 | 15.6 | 69.5 | 6.1 |  |

Total output = all output tokens ÷ the level's wall-clock time. That time includes time to first token, queueing, and the last requests finishing. SGLang bench_serving calls this output_throughput. Per-request decode = 1 ÷ median TPOT. TPOT is a request's time from first to last streamed text ÷ (output tokens − 1). It excludes time to first token. Total output does not equal clients times per-request decode. That product ignores differences between requests and changes in how many requests are active.
