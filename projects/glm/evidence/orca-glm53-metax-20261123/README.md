# Orca GLM-5.3-Flash W8A8 on 8 MetaX C550s

The 23 November 2026 run used the quantized Orca checkpoint, RAM-backed weights, vLLM TP8, BF16, and the prior benchmark profile with a 384-sequence limit and explicit CUDA graph sizes. [Server arguments](server-args.txt) and each stage's manifest record the setup, workload, arguments and tool hashes. The sweep kept up to the selected number of clients in flight, with ten requests per client and a 512-token cap. The context matrix used a 256-token cap and four requests per context and concurrency combination.

- The sweep completed 8,950 requests at 10 concurrency levels. Throughput peaked at 1,755 output tok/s at 256 clients. At 384 clients it fell to 1,501 tok/s and p95 time to first token rose from 2.22 s to 89.00 s.
- The matrix completed 72 requests over 15 cases. All 48 long-context responses recovered all three expected values. At 119,611 prompt tokens and four clients, median time to first token was 86.70 s.
- The metrics snapshots recorded zero preemptions across the 25 cases.

[Concurrency plot](sweep-plot/concurrency.png) · [Sweep data](sweep-plot/tables.md) · [Context plot](matrix-plot/context.png) · [Matrix data](matrix-plot/tables.md)
