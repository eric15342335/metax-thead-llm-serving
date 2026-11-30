## Short prompts

| Clients | Requests | Output tok/s | Req/s | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | TPOT p95 (ms) | Latency p50 (s) | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 152 | 0.30 | 0.18 | 0.83 | 5.9 | 169.5 | 6.4 | 3.2 |  |
| 2 | 16 | 263 | 0.51 | 0.19 | 0.58 | 7.0 | 143.6 | 7.9 | 3.8 |  |
| 4 | 16 | 411 | 0.80 | 0.19 | 1.51 | 8.6 | 116.8 | 9.9 | 4.8 |  |
| 8 | 16 | 684 | 1.33 | 0.37 | 0.58 | 10.4 | 96.1 | 12.6 | 5.6 |  |
| 16 | 32 | 941 | 1.84 | 0.62 | 2.22 | 14.2 | 70.2 | 16.3 | 8.1 |  |
| 32 | 64 | 1,442 | 2.82 | 0.77 | 1.92 | 18.7 | 53.6 | 21.3 | 10.5 |  |
| 64 | 128 | 2,216 | 4.33 | 0.60 | 1.96 | 25.3 | 39.5 | 29.8 | 13.6 |  |
| 128 | 256 | 2,954 | 5.77 | 0.63 | 2.43 | 36.6 | 27.3 | 42.9 | 19.5 |  |
| 256 | 512 | 3,194 | 6.24 | 20.02 | 21.38 | 36.5 | 27.4 | 42.1 | 38.0 |  |

Total output = all output tokens ÷ the level's wall-clock time. That time includes time to first token, queueing, and the last requests finishing. SGLang bench_serving calls this output_throughput. Per-request decode = 1 ÷ median TPOT. TPOT is a request's time from first to last streamed text ÷ (output tokens − 1). It excludes time to first token. Total output does not equal clients times per-request decode. That product ignores differences between requests and changes in how many requests are active.

\* Above 128 clients, the server runs 128 requests at once (--max-running-requests 128) and queues the rest. That limit flattens total output. This run cannot show whether the hardware saturates. Queued requests' time to first token includes their wait.

## Long context

| Prompt tokens | Clients | Requests | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | Output tok/s | Correct / finished | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3,986 | 1 | 4 | 0.40 | 0.74 | 4.4 | 225.9 | 114 | 3/3 |  |
| 3,986 | 2 | 4 | 0.56 | 0.75 | 6.5 | 154.7 | 142 | 4/4 |  |
| 3,986 | 4 | 4 | 1.27 | 1.47 | 6.1 | 162.7 | 199 | 4/4 |  |
| 16,120 | 1 | 4 | 1.61 | 5.63 | 4.0 | 251.3 | 42 | 4/4 |  |
| 16,120 | 2 | 4 | 1.76 | 2.90 | 4.1 | 244.7 | 66 | 4/4 |  |
| 16,120 | 4 | 4 | 4.17 | 5.84 | 18.1 | 55.2 | 94 | 4/4 |  |
| 64,104 | 1 | 4 | 7.03 | 7.81 | 4.5 | 220.3 | 21 | 4/4 |  |
| 64,104 | 2 | 4 | 7.34 | 13.05 | 29.2 | 34.2 | 20 | 4/4 |  |
| 64,104 | 4 | 4 | 18.02 | 26.90 | 89.3 | 11.2 | 23 | 3/3 |  |
| 131,132 | 1 | 4 | 17.40 | 18.86 | 4.6 | 215.7 | 10 | 4/4 |  |
| 131,132 | 2 | 4 | 26.13 | 34.41 | 40.5 | 24.7 | 11 | 4/4 |  |
| 131,132 | 4 | 4 | 43.65 | 66.12 | 118.8 | 8.4 | 11 | 3/3 |  |
| 262,020 | 1 | 4 | 45.85 | 48.05 | 5.2 | 191.0 | 4 | 2/2 |  |
| 262,020 | 2 | 4 | 68.27 | 90.76 | 136.6 | 7.3 | 3 | 4/4 |  |
| 262,020 | 4 | 4 | 113.62 | 174.99 | 331.3 | 3.0 | 4 | 4/4 |  |
