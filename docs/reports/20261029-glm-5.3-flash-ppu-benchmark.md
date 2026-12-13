# GLM max-reasoning inference benchmark — 29 October 2026

The short and long-context tests completed. A near-1M request finished in
307.98 seconds; the highest measured short-prompt rate was 2,760.75 output
tokens/s at concurrency 256. A prior 32K request triggered a watchdog timeout.
The same test passed after restart, but the cause remains unknown.

The deployment uses the W8A8 checkpoint, TP8, BF16 KV, and eight ZW810 96-GiB
PPUs. It loads the verified checkpoint from RAM and uses the isolated PCCL IPC
adaptation. Requests use `reasoning_effort=max`.

## Short prompts

The image-default C1 run stopped when the instance restarted. Its three completed
requests produced 12,046 tokens in 247.47 seconds, or 48.6763 tokens/s. Median
first-text latency was 0.1165 seconds. Two requests hit the 4,096-token cap, so
their completed-answer latency is unknown. Raw records:
`../evidence/benchmark-20261029/baseline-interrupted-c1.jsonl`.

A separate launcher enabled metrics and set `--mem-fraction-static 0.86`. It
kept the context limit, hardware preflights, RAM guard and live RAM keeper.
This fraction is experimental.

| Client concurrency | Output tokens/s | Requests | Reached output cap |
|---:|---:|---:|---:|
| 1 | 46.31 | 16 | 9 |
| 2 | 82.03 | 16 | 8 |
| 4 | 127.64 | 8 | 5 |
| 8 | 213.98 | 8 | 5 |
| 16 | 427.45 | 16 | 9 |
| 32 | 737.92 | 32 | 21 |
| 64 | 1,136.76 | 64 | 37 |
| 128 | 1,893.03 | 128 | 80 |
| 256 | 2,760.75 | 256 | 156 |

At C1, median first-text latency was 0.0855 seconds and median request latency
was 88.37 seconds. The C1 summary is in
`../evidence/benchmark-20261029/tuned-c1-summary.json`. Two additional C1
requests with a 16,384-token cap both finished naturally at 46.14 tokens/s.

At C256, 100 requests finished naturally. Higher concurrency was not tested.

The sweep used 16 requests at C1 and C2. At the user's request, C4–C256 used one
wave with at least eight requests, roughly half the original sample count. The
questions came from the prior DeepSeek corpus. Distinct early request IDs limited
prefix reuse. Throughput cases capped output, including reasoning, at 4,096
tokens. The two longer C1 requests and long-context cases allowed 16,384 tokens.

## Long contexts and prefix caching

The synthetic retrieval prompts repeat RFC 9293 text and contain three planted
values. Prompt sizes were calibrated with the deployed tokenizer; API counts also
include chat-template tokens. The concurrent cases use distinct early request IDs.
The prefix test sends the same 32K prompt twice. The scheduler can queue or
interleave concurrent requests, so client concurrency does not prove simultaneous
KV residency.

The first prefix test returned no response: all scheduler ranks hit the
300-second watchdog and the server exited. Logs do not establish the cause or
an OOM. After the user approved a restart from the same live RAM checkpoint,
both requests completed in 15.61 seconds. The second reused 32,512 of 32,766
prompt tokens, according to TP0 counters and the scheduler log. The restart
does not prove the original problem is fixed.

First-text latency includes prefill. Concurrent results are single waves. API
input rates include cached tokens, so they are not pure prefill rates. Output
token counts include reasoning.

| Target | Actual prompt tokens per request | Concurrency | First text p50 / p95 | Total wall time | Natural completions |
|---|---:|---:|---:|---:|---:|
| 128K | 131,097 | 1 | 24.52 s / n/a | 28.14 s | 1/1 |
| 256K | 261,588 | 1 | 65.16 s / n/a | 70.67 s | 1/1 |
| 128K | 131,102 | 8 | 123.65 s / 206.75 s | 223.06 s | 8/8 |
| 256K | 261,593 | 4 | 147.42 s / 204.12 s | 214.84 s | 4/4 |
| 1M target | 999,392 | 1 | 298.44 s / n/a | 307.98 s | 1/1 |

The 1M-target request generated 366 tokens. Estimated time per output token
(TPOT) was 25.46 ms, or about 39.3 tokens/s after first text. It did not test
the exact 1,048,576-token limit.

All 17 responses, including the prefix test, recovered the three planted
values. Only 3/17 returned strict JSON as requested; the other 14 wrapped the
JSON in Markdown fences. This is a narrow retrieval check.

TP0 counters show no cached input tokens for the 128K C1, 128K C8 or 1M C1
runs. The 256K C1 and C4 runs reused 3,328 and 31,232 tokens respectively.
Across both prefix-test requests, 32,512 of 65,532 prompt tokens were reused.

During the 1M run, sampled allocation was 95,796–96,416 MiB per card out of
98,304 MiB (97.5–98.1%). This does not establish a safe maximum. Utilization
samples are coarse and include idle periods. Two independent 1M-target requests
plus their 16,384-token output budgets exceed the 2,012,672-token pool. The
suite skipped that concurrent test; the capacity check required at least
2,050,000 token slots.

Completed short-run summaries and failure logs are in
`../evidence/benchmark-20261029/completed-results-20261029.tar.gz`. Retry
summaries, requests, telemetry and server log are in
`../evidence/benchmark-20261029/long-results-retry-20261029.tar.gz`.

## Measurement notes

For each request, the collector preserves stream event timings, usage, reasoning,
answer, finish reason and wall time. Summaries report aggregate input/output and
request rates, first generated text, request latency, first answer, stream-event
gaps and estimated time per output token. Streaming chunks can contain multiple
tokens; event gaps are not exact inter-token latency. The TPOT estimate divides
first-to-last text time by completion tokens minus one, so it can be affected by
buffering and non-text tokens. Tail percentiles from small samples are indicative.
Ten-second telemetry includes per-card PPU and memory activity, allocated memory,
power, temperature, host process/RAM data and available server metrics.

The collector and corpus preparer adapt `projects/deepseek/benchmarks/` tools.
These 29 October runs used the GLM copies `projects/glm/scripts/serving_sweep.py`
and `prepare_context_cases.py`, plus `launch_benchmark_from_ram.py`. They are kept in
git commit `162f11d`; later on 29 October they were merged into the shared
`lib/` tools and a `launch_from_ram.py` option.
Python changes passed Ruff, formatting, Pylint, strict mypy and pyscn before
execution; the prior five stream/timing tests passed. Bash syntax checks passed.
Remote files are under `/root/glm-ppu-validation/benchmarks-20261029/`; local copies
of its run scripts are in `../evidence/benchmark-20261029/scripts/`. The active
controller retains logs and partial results. A failure must be investigated before
continuing; no automatic cache/checkpoint deletion is performed.

References: [GLM model card](https://huggingface.co/zai-org/GLM-5.3-Flash),
[SGLang tuning](https://docs.sglang.io/docs/advanced_features/hyperparameter_tuning).
