## Short prompts

| Run | Clients | Requests | Output tok/s | Req/s | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | TPOT p95 (ms) | Latency p50 (s) | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MTP speculative decoding on | 1 | 16 | 97 | 0.19 | 0.10 | 0.13 | 10.2 | 98.1 | 10.8 | 5.3 |  |
| MTP speculative decoding on | 2 | 16 | 178 | 0.35 | 0.13 | 0.45 | 10.7 | 93.6 | 11.8 | 5.7 |  |
| MTP speculative decoding on | 4 | 16 | 306 | 0.60 | 0.13 | 0.47 | 12.2 | 81.9 | 13.4 | 6.4 |  |
| MTP speculative decoding on | 8 | 16 | 540 | 1.06 | 0.14 | 0.46 | 13.4 | 74.8 | 14.7 | 7.1 |  |
| MTP speculative decoding on | 16 | 32 | 878 | 1.72 | 0.31 | 0.59 | 16.7 | 59.8 | 18.9 | 8.9 |  |
| MTP speculative decoding on | 32 | 64 | 1,272 | 2.48 | 0.62 | 1.13 | 22.9 | 43.7 | 26.2 | 12.3 |  |
| MTP speculative decoding on | 64 | 128 | 1,723 | 3.37 | 0.36 | 0.68 | 34.8 | 28.7 | 39.5 | 18.3 |  |
| MTP speculative decoding on | 128 | 256 | 1,986 | 3.88 | 0.47 | 1.21 | 57.8 | 17.3 | 64.4 | 30.2 |  |
| off | 1 | 16 | 74 | 0.14 | 0.08 | 0.17 | 13.2 | 75.7 | 14.0 | 6.8 |  |
| off | 2 | 16 | 126 | 0.25 | 0.14 | 0.62 | 15.5 | 64.4 | 15.6 | 8.1 |  |
| off | 4 | 16 | 243 | 0.47 | 0.15 | 0.19 | 16.2 | 61.8 | 16.2 | 8.4 |  |
| off | 8 | 16 | 472 | 0.92 | 0.16 | 0.17 | 16.7 | 59.9 | 16.7 | 8.7 |  |
| off | 16 | 32 | 856 | 1.67 | 0.25 | 0.26 | 18.3 | 54.6 | 18.3 | 9.6 |  |
| off | 32 | 64 | 1,498 | 2.92 | 0.40 | 0.48 | 20.5 | 48.7 | 20.6 | 10.9 |  |
| off | 64 | 128 | 2,386 | 4.66 | 0.63 | 0.68 | 25.6 | 39.1 | 26.0 | 13.7 |  |
| off | 128 | 256 | 2,862 | 5.59 | 0.84 | 1.29 | 35.3 | 28.3 | 36.4 | 18.9 |  |

Total output = all output tokens ÷ the level's wall-clock time. That time includes time to first token, queueing, and the last requests finishing. SGLang bench_serving calls this output_throughput. Per-request decode = 1 ÷ median TPOT. TPOT is a request's time from first to last streamed text ÷ (output tokens − 1). It excludes time to first token. Total output does not equal clients times per-request decode. That product ignores differences between requests and changes in how many requests are active.

## Long context

| Prompt tokens | Run | Clients | Requests | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | Output tok/s | Correct / finished | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,075 | MTP speculative decoding on | 1 | 4 | 0.63 | 0.65 | 6.9 | 144.5 | 98 | 4/4 |  |
| 4,075 | MTP speculative decoding on | 2 | 4 | 0.89 | 1.12 | 8.7 | 115.2 | 141 | 4/4 |  |
| 4,075 | MTP speculative decoding on | 4 | 4 | 1.46 | 2.15 | 14.4 | 69.4 | 165 | 4/4 |  |
| 4,075 | off | 1 | 4 | 0.57 | 0.59 | 13.2 | 75.7 | 61 | 4/4 |  |
| 4,075 | off | 2 | 4 | 0.60 | 1.03 | 17.0 | 58.9 | 92 | 4/4 |  |
| 4,075 | off | 4 | 4 | 1.40 | 2.06 | 19.7 | 50.8 | 129 | 4/4 |  |
| 16,132 | MTP speculative decoding on | 1 | 4 | 2.68 | 2.74 | 7.1 | 141.5 | 52 | 4/4 |  |
| 16,132 | MTP speculative decoding on | 2 | 4 | 3.86 | 5.15 | 12.5 | 79.7 | 67 | 2/2 |  |
| 16,132 | MTP speculative decoding on | 4 | 4 | 6.48 | 9.82 | 27.6 | 36.2 | 69 | 4/4 |  |
| 63,946 | MTP speculative decoding on | 1 | 4 | 15.37 | 15.47 | 7.9 | 126.4 | 14 | 4/4 |  |
| 63,946 | MTP speculative decoding on | 2 | 4 | 23.07 | 30.40 | 38.1 | 26.3 | 15 | 2/2 |  |
| 63,946 | MTP speculative decoding on | 4 | 4 | 38.32 | 58.18 | 105.6 | 9.5 | 14 | 3/3 |  |
| 131,048 | MTP speculative decoding on | 1 | 4 | 46.42 | 47.31 | 8.8 | 113.7 | 5 | 2/2 |  |
| 131,048 | MTP speculative decoding on | 2 | 4 | 68.52 | 91.54 | 100.2 | 10.0 | 5 | 2/2 |  |
| 131,048 | MTP speculative decoding on | 4 | 4 | 115.24 | 176.88 | 297.6 | 3.4 | 5 | 1/1 |  |
| 131,048 | off | 1 | 4 | 43.87 | 43.96 | 16.3 | 61.3 | 5 | 1/1 |  |
| 131,048 | off | 2 | 4 | 65.50 | 87.32 | 110.1 | 9.1 | 5 | 3/3 |  |
| 131,048 | off | 4 | 4 | 109.49 | 168.41 | 308.6 | 3.2 | 5 | 1/1 |  |
| 259,635 | off | 1 | 4 | 141.32 | 141.55 | 20.0 | 49.9 | 2 | 1/1 |  |
| 259,635 | off | 2 | 4 | 211.43 | 281.61 | 302.2 | 3.3 | 2 | 1/1 |  |
| 259,635 | off | 4 | 4 | 352.37 | 541.59 | 861.8 | 1.2 | 2 | 0/0 |  |
