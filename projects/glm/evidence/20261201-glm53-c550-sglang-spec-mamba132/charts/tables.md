## Short prompts

| Run | Clients | Requests | Output tok/s | Req/s | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | 1 / TPOT p50 (tok/s) | TPOT p95 (ms) | Latency p50 (s) | Preemptions / retractions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 SSM states | 1 | 16 | 86 | 0.17 | 0.20 | 0.32 | 11.1 | 90.4 | 12.1 | 5.9 |  |
| BF16 SSM states | 8 | 16 | 415 | 0.81 | 0.87 | 1.04 | 17.5 | 57.1 | 20.3 | 9.6 |  |
| BF16 SSM states | 32 | 64 | 1,039 | 2.03 | 0.91 | 1.10 | 28.2 | 35.5 | 31.7 | 15.1 |  |
| BF16 SSM states | 64 | 128 | 1,399 | 2.73 | 0.52 | 0.65 | 42.2 | 23.7 | 48.6 | 22.0 |  |
| BF16 SSM states | 128 | 256 | 1,891 | 3.69 | 0.81 | 0.98 | 63.2 | 15.8 | 71.3 | 33.1 |  |
| FP32 SSM states | 1 | 16 | 86 | 0.17 | 0.19 | 0.22 | 11.1 | 89.8 | 12.0 | 5.9 |  |
| FP32 SSM states | 8 | 16 | 416 | 0.81 | 0.39 | 0.51 | 17.7 | 56.4 | 19.7 | 9.4 |  |
| FP32 SSM states | 32 | 64 | 1,019 | 1.99 | 0.43 | 0.59 | 29.7 | 33.7 | 33.3 | 15.6 |  |
| FP32 SSM states | 64 | 128 | 1,380 | 2.69 | 0.51 | 0.65 | 43.6 | 22.9 | 49.3 | 22.8 |  |
| FP32 SSM states | 128 | 256 | 1,802 | 3.52 | 0.78 | 0.94 | 68.4 | 14.6 | 76.4 | 35.5 |  |

Total output = all output tokens ÷ the level's wall-clock time. That time includes time to first token, queueing, and the last requests finishing. SGLang bench_serving calls this output_throughput. Per-request decode = 1 ÷ median TPOT. TPOT is a request's time from first to last streamed text ÷ (output tokens − 1). It excludes time to first token. Total output does not equal clients times per-request decode. That product ignores differences between requests and changes in how many requests are active.
