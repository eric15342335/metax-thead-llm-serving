## Short prompts

| Run | Clients | Requests | Output tok/s | Req/s | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | TPOT p95 (ms) | Latency p50 (s) | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fusion off | 1 | 16 | 83 | 0.16 | 0.21 | 0.24 | 11.7 | 85.8 | 12.3 | 6.2 |  |
| fusion off | 2 | 16 | 148 | 0.29 | 0.24 | 0.47 | 13.0 | 76.9 | 13.6 | 6.9 |  |
| fusion off | 4 | 16 | 255 | 0.50 | 0.25 | 0.45 | 14.6 | 68.6 | 15.9 | 7.7 |  |
| fusion off | 8 | 16 | 423 | 0.83 | 0.42 | 0.46 | 17.5 | 57.0 | 20.0 | 9.4 |  |
| fusion off | 16 | 32 | 580 | 1.13 | 1.14 | 1.79 | 24.5 | 40.7 | 27.8 | 13.5 |  |
| fusion off | 31 | 62 | 820 | 1.60 | 0.52 | 0.53 | 35.8 | 28.0 | 41.2 | 18.7 |  |
| fusion on | 1 | 16 | 86 | 0.17 | 0.22 | 0.28 | 11.3 | 88.3 | 11.7 | 6.0 |  |
| fusion on | 2 | 16 | 148 | 0.29 | 0.23 | 0.70 | 12.8 | 78.4 | 13.7 | 6.8 |  |
| fusion on | 4 | 16 | 249 | 0.49 | 0.34 | 1.59 | 14.4 | 69.6 | 16.1 | 8.0 |  |
| fusion on | 8 | 16 | 409 | 0.80 | 0.55 | 1.38 | 17.2 | 58.1 | 18.8 | 9.6 |  |
| fusion on | 16 | 32 | 592 | 1.16 | 0.69 | 1.60 | 24.3 | 41.1 | 27.4 | 13.0 |  |
| fusion on | 31 | 62 | 832 | 1.62 | 0.76 | 1.53 | 34.6 | 28.9 | 39.1 | 18.3 |  |

Total output = all output tokens ÷ the level's wall-clock time. That time includes time to first token, queueing, and the last requests finishing. SGLang bench_serving calls this output_throughput. Per-request decode = 1 ÷ median TPOT. TPOT is a request's time from first to last streamed text ÷ (output tokens − 1). It excludes time to first token. Total output does not equal clients times per-request decode. That product ignores differences between requests and changes in how many requests are active.
