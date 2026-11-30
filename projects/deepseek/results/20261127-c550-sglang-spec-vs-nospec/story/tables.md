## Short prompts

| Run | Clients | Requests | Output tok/s | Req/s | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | TPOT p95 (ms) | Latency p50 (s) | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DSpark | 1 | 16 | 152 | 0.30 | 0.18 | 0.83 | 5.9 | 169.5 | 6.4 | 3.2 |  |
| DSpark | 2 | 16 | 263 | 0.51 | 0.19 | 0.58 | 7.0 | 143.6 | 7.9 | 3.8 |  |
| DSpark | 4 | 16 | 411 | 0.80 | 0.19 | 1.51 | 8.6 | 116.8 | 9.9 | 4.8 |  |
| DSpark | 8 | 16 | 684 | 1.33 | 0.37 | 0.58 | 10.4 | 96.1 | 12.6 | 5.6 |  |
| DSpark | 16 | 32 | 941 | 1.84 | 0.62 | 2.22 | 14.2 | 70.2 | 16.3 | 8.1 |  |
| DSpark | 32 | 64 | 1,442 | 2.82 | 0.77 | 1.92 | 18.7 | 53.6 | 21.3 | 10.5 |  |
| DSpark | 64 | 128 | 2,216 | 4.33 | 0.60 | 1.96 | 25.3 | 39.5 | 29.8 | 13.6 |  |
| DSpark | 128 | 256 | 2,954 | 5.77 | 0.63 | 2.43 | 36.6 | 27.3 | 42.9 | 19.5 |  |
| DSpark | 256 | 512 | 3,194 | 6.24 | 20.02 | 21.38 | 36.5 | 27.4 | 42.1 | 38.0 |  |
| No speculative decoding | 1 | 16 | 77 | 0.15 | 0.18 | 0.21 | 12.5 | 79.8 | 12.6 | 6.6 |  |
| No speculative decoding | 2 | 16 | 141 | 0.28 | 0.18 | 0.77 | 13.6 | 73.7 | 13.8 | 7.1 |  |
| No speculative decoding | 4 | 16 | 258 | 0.50 | 0.18 | 1.04 | 14.7 | 67.8 | 15.0 | 7.7 |  |
| No speculative decoding | 8 | 16 | 426 | 0.83 | 0.55 | 1.12 | 17.5 | 57.1 | 17.6 | 9.6 |  |
| No speculative decoding | 16 | 32 | 734 | 1.43 | 0.57 | 1.14 | 20.4 | 49.1 | 20.5 | 11.2 |  |
| No speculative decoding | 32 | 64 | 1,280 | 2.50 | 0.54 | 1.08 | 23.5 | 42.6 | 24.2 | 12.8 |  |
| No speculative decoding | 64 | 128 | 2,049 | 4.00 | 0.68 | 1.17 | 29.8 | 33.5 | 30.4 | 16.0 |  |
| No speculative decoding | 128 | 256 | 3,212 | 6.27 | 0.97 | 1.79 | 37.8 | 26.4 | 39.3 | 20.4 |  |
| No speculative decoding | 256 | 512 | 3,337 | 6.52 | 1.65 | 2.80 | 63.2 | 15.8 | 69.7 | 33.9 |  |
| No speculative decoding | 384 | 768 | 3,500 | 6.84 | 3.29 | 15.56 | 84.9 | 11.8 | 122.1 | 49.1 | 780 |

Total output = all output tokens ÷ the level's wall-clock time. That time includes time to first token, queueing, and the last requests finishing. SGLang bench_serving calls this output_throughput. Per-request decode = 1 ÷ median TPOT. TPOT is a request's time from first to last streamed text ÷ (output tokens − 1). It excludes time to first token. Total output does not equal clients times per-request decode. That product ignores differences between requests and changes in how many requests are active.

\* DSpark: Above 128 clients, the server runs 128 requests at once (--max-running-requests 128) and queues the rest. That limit flattens total output. This run cannot show whether the hardware saturates. Queued requests' time to first token includes their wait.

## Long context

| Prompt tokens | Run | Clients | Requests | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | Output tok/s | Correct / finished | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3,986 | DSpark | 1 | 4 | 0.40 | 0.74 | 4.4 | 225.9 | 114 | 3/3 |  |
| 3,986 | DSpark | 2 | 4 | 0.56 | 0.75 | 6.5 | 154.7 | 142 | 4/4 |  |
| 3,986 | DSpark | 4 | 4 | 1.27 | 1.47 | 6.1 | 162.7 | 199 | 4/4 |  |
| 3,986 | No speculative decoding | 1 | 4 | 0.40 | 0.72 | 12.6 | 79.3 | 51 | 4/4 | 0 |
| 3,986 | No speculative decoding | 2 | 4 | 0.57 | 0.75 | 15.5 | 64.5 | 89 | 4/4 | 0 |
| 3,986 | No speculative decoding | 4 | 4 | 1.28 | 1.47 | 17.0 | 58.7 | 113 | 4/4 | 0 |
| 16,120 | DSpark | 1 | 4 | 1.61 | 5.63 | 4.0 | 251.3 | 42 | 4/4 |  |
| 16,120 | DSpark | 2 | 4 | 1.76 | 2.90 | 4.1 | 244.7 | 66 | 4/4 |  |
| 16,120 | DSpark | 4 | 4 | 4.17 | 5.84 | 18.1 | 55.2 | 94 | 4/4 |  |
| 16,120 | No speculative decoding | 1 | 4 | 1.55 | 4.12 | 12.8 | 78.3 | 30 | 4/4 | 0 |
| 16,120 | No speculative decoding | 2 | 4 | 1.75 | 2.88 | 19.9 | 50.2 | 51 | 4/4 | 0 |
| 16,120 | No speculative decoding | 4 | 4 | 4.19 | 5.86 | 30.7 | 32.5 | 63 | 4/4 | 0 |
| 64,104 | DSpark | 1 | 4 | 7.03 | 7.81 | 4.5 | 220.3 | 21 | 4/4 |  |
| 64,104 | DSpark | 2 | 4 | 7.34 | 13.05 | 29.2 | 34.2 | 20 | 4/4 |  |
| 64,104 | DSpark | 4 | 4 | 18.02 | 26.90 | 89.3 | 11.2 | 23 | 3/3 |  |
| 64,104 | No speculative decoding | 1 | 4 | 7.03 | 7.80 | 13.2 | 75.6 | 17 | 4/4 | 0 |
| 64,104 | No speculative decoding | 2 | 4 | 7.29 | 12.99 | 32.9 | 30.4 | 21 | 3/3 | 0 |
| 64,104 | No speculative decoding | 4 | 4 | 18.11 | 27.02 | 109.1 | 9.2 | 18 | 4/4 | 0 |
| 131,132 | DSpark | 1 | 4 | 17.40 | 18.86 | 4.6 | 215.7 | 10 | 4/4 |  |
| 131,132 | DSpark | 2 | 4 | 26.13 | 34.41 | 40.5 | 24.7 | 11 | 4/4 |  |
| 131,132 | DSpark | 4 | 4 | 43.65 | 66.12 | 118.8 | 8.4 | 11 | 3/3 |  |
| 131,132 | No speculative decoding | 1 | 4 | 17.44 | 18.50 | 14.3 | 69.9 | 10 | 3/3 | 0 |
| 131,132 | No speculative decoding | 2 | 4 | 17.92 | 32.05 | 97.3 | 10.3 | 8 | 3/3 | 0 |
| 131,132 | No speculative decoding | 4 | 4 | 43.73 | 66.23 | 135.9 | 7.4 | 12 | 3/3 | 0 |
| 262,020 | DSpark | 1 | 4 | 45.85 | 48.05 | 5.2 | 191.0 | 4 | 2/2 |  |
| 262,020 | DSpark | 2 | 4 | 68.27 | 90.76 | 136.6 | 7.3 | 3 | 4/4 |  |
| 262,020 | DSpark | 4 | 4 | 113.62 | 174.99 | 331.3 | 3.0 | 4 | 4/4 |  |
| 262,020 | No speculative decoding | 1 | 4 | 46.32 | 48.27 | 14.7 | 68.0 | 3 | 4/4 | 0 |
| 262,020 | No speculative decoding | 2 | 4 | 69.23 | 92.61 | 105.1 | 9.5 | 5 | 2/2 | 0 |
| 262,020 | No speculative decoding | 4 | 4 | 114.47 | 175.34 | 293.9 | 3.4 | 4 | 3/3 | 0 |
