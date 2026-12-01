## Short prompts

| Clients | Requests | Output tok/s | Req/s | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | TPOT p95 (ms) | Latency p50 (s) | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 86 | 0.17 | 0.20 | 0.23 | 11.2 | 89.0 | 12.0 | 5.9 |  |
| 2 | 16 | 148 | 0.29 | 0.23 | 0.62 | 12.7 | 78.7 | 13.4 | 6.7 |  |
| 4 | 16 | 262 | 0.51 | 0.27 | 0.63 | 14.4 | 69.6 | 15.9 | 7.7 |  |
| 8 | 16 | 423 | 0.83 | 0.41 | 0.67 | 17.3 | 57.9 | 19.0 | 9.2 |  |
| 16 | 32 | 634 | 1.24 | 0.53 | 0.65 | 24.0 | 41.7 | 25.8 | 12.6 |  |
| 32 | 64 | 866 | 1.69 | 0.47 | 0.57 | 35.0 | 28.6 | 40.0 | 18.3 |  |
| 48 | 96 | 866 | 1.71 | 0.53 | 0.63 | 52.7 | 19.0 | 58.6 | 27.4 |  |
| 64 | 128 | 1,088 | 2.12 | 0.57 | 0.68 | 55.2 | 18.1 | 61.9 | 28.8 |  |
| 96 | 192 | 1,238 | 2.42 | 0.81 | 0.97 | 72.7 | 13.8 | 81.1 | 38.0 |  |
| 128 | 256 | 1,380 | 2.70 | 0.91 | 1.11 | 88.7 | 11.3 | 99.0 | 46.0 |  |

Total output = all output tokens ÷ the level's wall-clock time. That time includes time to first token, queueing, and the last requests finishing. SGLang bench_serving calls this output_throughput. Per-request decode = 1 ÷ median TPOT. TPOT is a request's time from first to last streamed text ÷ (output tokens − 1). It excludes time to first token. Total output does not equal clients times per-request decode. That product ignores differences between requests and changes in how many requests are active.
