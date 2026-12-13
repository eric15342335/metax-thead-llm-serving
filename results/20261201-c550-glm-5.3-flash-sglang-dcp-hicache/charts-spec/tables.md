## Short prompts

| Run | Clients | Requests | Output tok/s | Req/s | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | TPOT p95 (ms) | Latency p50 (s) | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NEXTN (2 steps, top-k 1, 3 draft tokens) | 1 | 16 | 86 | 0.17 | 0.20 | 0.23 | 11.2 | 89.0 | 12.0 | 5.9 |  |
| NEXTN (2 steps, top-k 1, 3 draft tokens) | 2 | 16 | 148 | 0.29 | 0.23 | 0.62 | 12.7 | 78.7 | 13.4 | 6.7 |  |
| NEXTN (2 steps, top-k 1, 3 draft tokens) | 4 | 16 | 262 | 0.51 | 0.27 | 0.63 | 14.4 | 69.6 | 15.9 | 7.7 |  |
| NEXTN (2 steps, top-k 1, 3 draft tokens) | 8 | 16 | 423 | 0.83 | 0.41 | 0.67 | 17.3 | 57.9 | 19.0 | 9.2 |  |
| NEXTN (2 steps, top-k 1, 3 draft tokens) | 16 | 32 | 634 | 1.24 | 0.53 | 0.65 | 24.0 | 41.7 | 25.8 | 12.6 |  |
| NEXTN (2 steps, top-k 1, 3 draft tokens) | 32 | 64 | 866 | 1.69 | 0.47 | 0.57 | 35.0 | 28.6 | 40.0 | 18.3 |  |
| NEXTN (2 steps, top-k 1, 3 draft tokens) | 48 | 96 | 866 | 1.71 | 0.53 | 0.63 | 52.7 | 19.0 | 58.6 | 27.4 |  |
| NEXTN (2 steps, top-k 1, 3 draft tokens) | 64 | 128 | 1,088 | 2.12 | 0.57 | 0.68 | 55.2 | 18.1 | 61.9 | 28.8 |  |
| NEXTN (2 steps, top-k 1, 3 draft tokens) | 96 | 192 | 1,238 | 2.42 | 0.81 | 0.97 | 72.7 | 13.8 | 81.1 | 38.0 |  |
| NEXTN (2 steps, top-k 1, 3 draft tokens) | 128 | 256 | 1,380 | 2.70 | 0.91 | 1.11 | 88.7 | 11.3 | 99.0 | 46.0 |  |
| No speculative decoding | 1 | 16 | 57 | 0.11 | 0.19 | 0.21 | 17.3 | 57.8 | 17.4 | 9.0 |  |
| No speculative decoding | 2 | 16 | 103 | 0.20 | 0.20 | 0.38 | 18.9 | 52.9 | 19.1 | 9.9 |  |
| No speculative decoding | 4 | 16 | 187 | 0.37 | 0.22 | 0.60 | 20.8 | 48.1 | 20.9 | 10.9 |  |
| No speculative decoding | 8 | 16 | 342 | 0.67 | 0.38 | 0.39 | 22.7 | 44.0 | 22.9 | 12.0 |  |
| No speculative decoding | 16 | 32 | 553 | 1.08 | 0.49 | 0.61 | 28.0 | 35.7 | 28.1 | 14.8 |  |
| No speculative decoding | 32 | 64 | 811 | 1.58 | 0.46 | 0.49 | 38.6 | 25.9 | 38.8 | 20.2 |  |
| No speculative decoding | 48 | 96 | 901 | 1.76 | 0.51 | 0.54 | 52.2 | 19.1 | 52.5 | 27.2 |  |
| No speculative decoding | 64 | 128 | 1,217 | 2.38 | 0.54 | 0.58 | 51.6 | 19.4 | 51.9 | 26.9 |  |
| No speculative decoding | 96 | 192 | 1,492 | 2.91 | 0.78 | 0.87 | 62.9 | 15.9 | 63.3 | 32.9 |  |
| No speculative decoding | 128 | 256 | 1,687 | 3.30 | 0.90 | 0.97 | 74.1 | 13.5 | 74.3 | 38.8 |  |

Total output = all output tokens ÷ the level's wall-clock time. That time includes time to first token, queueing, and the last requests finishing. SGLang bench_serving calls this output_throughput. Per-request decode = 1 ÷ median TPOT. TPOT is a request's time from first to last streamed text ÷ (output tokens − 1). It excludes time to first token. Total output does not equal clients times per-request decode. That product ignores differences between requests and changes in how many requests are active.
