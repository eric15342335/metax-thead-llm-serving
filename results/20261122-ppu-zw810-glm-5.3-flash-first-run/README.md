# GLM 5.3 Flash W8A8 on eight ZW810 PPUs

## PCCL device order and algorithm

All six graph audits and 42 timed AllReduce tests passed their correctness checks. Timed runs used the SDK single-process binary, eight ranks, 10 warmups and 50 timed iterations per payload. Payloads ranged from 8 KiB to 128 MiB. The table shows out-of-place results for selected sizes.

| Device order | Algorithm | 8 KiB CPU time (µs) | 2 MiB bus bandwidth (GB/s) | 64 MiB bus bandwidth (GB/s) | 128 MiB bus bandwidth (GB/s) |
|---|---|---:|---:|---:|---:|
| Numeric | Default | 62.09 | 56.71 | 150.94 | 157.35 |
| ICN | Default | 61.41 | 56.56 | 150.76 | 157.30 |
| Numeric | Ring | 85.82 | 37.90 | 151.19 | 156.94 |
| ICN | Ring | 88.34 | 37.44 | 128.20 | 157.24 |
| Numeric | Tree | 90.38 | 36.68 | 73.24 | 94.27 |
| ICN | Tree | 87.84 | 36.19 | 75.83 | 106.66 |

The default graph reported ICN within the node for both device orders. Its first channel under numeric order was 0, 1, 2, 3, 5, 7, 4, 6 and the physical topology shows ICN1 for every edge of that cycle. Device reordering changed the graph and moved the measured timings by little under the default algorithm. Retain the default algorithm for serving comparisons. Device-order promotion requires end-to-end evidence.

Raw logs and graph XML are in pccl.tar. The timed test reports CPU time for FP32 sum and uses installed PCCL. The serving benchmark separately measures the frozen runtime and its TP8 inference path.

## Phase 0 serving baseline

The frozen TP8 launcher completed startup from the live RAM checkpoint. The server returned HTTP 200 on /health and started the first short C1 replicate. TP0 reported 2,012,672 KV tokens, 1,188 Mamba slots, and an effective running-request cap of 237. The configured context length was 1,048,576. Workload measurements are pending.

The first short C1 replicate completed 16 requests at 45.84 output tokens/s. Median first-text latency was 119.53 ms and median TPOT was 21.71 ms. The remaining replicates are needed to estimate variance and apply the promotion thresholds.

The first replicate took 17.9 minutes for 49,223 output tokens. Nine requests stopped naturally and seven reached the 4,096-token cap. Its raw records (baseline-c1-r1.tar) were deleted on 13 December 2026: the second replicate reproduced it.

The first 16,384-token output-cap C1 replicate completed all four requests naturally at 46.03 output tokens/s and 21.69 ms median TPOT. The first C256 replicate completed all 256 requests at 2,036.96 output tokens/s and 68.80 ms median TPOT. Of those, 147 stopped naturally. The scheduler reached 237 active requests with nine still queued in one sample. The one-second retraction guard did not trigger in the first C256 run.

The completed C256 and 16K-output C1 records, telemetry, and before/after metrics are in baseline-r1-extra.tar. Use the current baseline replicates for A/B comparisons. The October results provide historical context because the original expanded C256 input file was unavailable and this run rebuilt it from the preserved 16-query corpus.

The second short C1 replicate completed 16 requests at 46.06 output tokens/s and 21.63 ms median TPOT. Seven stopped naturally. Its raw records (baseline-c1-r2.tar) were deleted on 13 December 2026 for the same reason.

The full payload sweep also showed two larger differences under the default algorithm. At 48 KiB, ICN order took 61.97 µs versus 74.90 µs for numeric order (17.26% lower). At 8 MiB, it took 159.10 µs versus 211.35 µs (24.72% lower). These are single timed trials per cell. The 48 KiB result meets the microbenchmark threshold for taking the ICN order into the serving A/B.

C256 replicate 2 completed all 256 requests at 2,684.94 output tokens/s and 65.27 ms median TPOT, with 136 natural stops and zero sampled retractions. Median first-text latency fell from 71.50 s to 2.17 s. The server log confirms Triton kernels compiled during the first timed C256 run, so mark that sample as cold JIT and retain it. Assess warm performance separately with comparable warmup on both device orders.

The existing plotter generated baseline-r2-plot/concurrency.png and its table. The retraction column is blank because this runtime exposes an instantaneous gauge, whereas the plotter computes deltas of cumulative counters. The C256 guard sampled the gauge separately and did not observe a positive value.

C1 replicate 3 completed all 16 requests at 46.01 output tokens/s and 21.66 ms median TPOT. Five stopped naturally. Across three 4K-cap C1 replicates, mean throughput was 45.97 output tokens/s with 0.25% sample CV. The plan's 5% minimum improvement is therefore the general C1 promotion threshold. The stricter EAGLE thresholds still apply.

The third 16K-output C1 replicate finished all four requests naturally at 46.11 output tokens/s. C256 replicate 3 completed all 256 at 2,684.26 output tokens/s and 64.98 ms median TPOT. Warm C256 replicates 2 and 3 averaged 2,684.60 output tokens/s. Preserve cold replicate 1 separately when interpreting the device-order comparison.

All three 32K cold/warm pairs completed. The 95% VRAM guard stopped baseline context testing during the first 128K case at a sampled 93,528 MiB. The run cannot establish a safe numeric-order long-context baseline at static fraction 0.86. Its partial context records and guard logs are in baseline-context.tar. Exact prompt preparation encountered HTTP 503 as the baseline was stopping. Run it again on a healthy server outside timed cases. ICN serving startup has begun from the same RAM keeper.

Every 32K cold and warm response contained all three planted values. First-text latency was 30.72/0.94 s, 2.69/0.19 s, and 2.72/0.18 s for the three cold/warm pairs. The first cold run included the initial workload shape and should be interpreted separately from the subsequent cold-cache trials.
Prometheus snapshots showed zero cached prompt tokens on every cold request and 32,512 on every warm request.

PCCL audit logs verify the reorder at the physical bus level. Rank 0–3 were unchanged. Rank 4–7 bus IDs changed from 110000, 186000, 1aa000, 1ce000 to 186000, 110000, 1ce000, 1aa000. The ICN serving process inherited the same CUDA_VISIBLE_DEVICES order and passed its eight-rank collective preflight.

The guarded 128K request still returned a natural completion. Its actual prompt had 131,097 tokens and first text arrived in 23.57 s. The VRAM breach disqualifies this profile for long-context promotion. Retain the timing as evidence from that one run.

## ICN serving device-order A/B

ICN replicate 1 completed 16 C1 requests at 45.83 output tokens/s and 21.78 ms median TPOT. C256 completed all 256 at 2,643.11 output tokens/s with 2.49 s median first-text latency and no positive TP0 retraction samples. The C256 rate was 1.55% below the mean of warm numeric replicates 2 and 3. Two more ICN replicates are pending.
All three ICN C1 replicates completed. Their mean of 45.92 output tokens/s was 0.12% below the numeric baseline mean. C1 does not support promoting ICN order.

Across three ICN C256 runs, mean throughput was 2,645.21 output tokens/s, 1.47% below the warm numeric baseline. All 768 requests completed. The ICN context guard stopped the server after a 93,832 MiB sample. Retain numeric order and default PCCL for the next profile. The serving results fall short of the promotion gate. Full ICN evidence is preserved in icn-full.tar.

## FlashMLA sparse

The frozen launcher accepted FlashMLA sparse for DSA prefill and decode with page size 256. Model loading proceeded, then graph capture failed in the installed KPool tail check. With index_kpool greater than 1, that check allows only FA3, TileLang, and TRTLLM for the affected path. It does not use page size, so changing to 64 would leave the reported failure in place. Keep TileLang and shared-expert fusion disabled. EAGLE 3/1/4 was queued next using the live RAM checkpoint.

## EAGLE

The 1,048,576-context EAGLE 3/1/4 launch failed during decode graph capture. The frozen SM80 KPool BF16 adapter rejected max_context_len above 262,208. The RAM keeper survived. Retrying the low-concurrency EAGLE workload with a 262,144 context limit and overlap still enabled. This is a separate short-workload profile and its context limit differs from the original numeric baseline.
EAGLE 3/1/4 at 256K completed its first C1 replicate at 37.44 output tokens/s and 25.15 ms median TPOT. Seven of sixteen requests stopped naturally. The complete replicate is preserved in eagle-314-c1-r1.tar.
The arithmetic mean of 126 nonzero TP0 acceptance-gauge samples was 1.88 tokens per verification step. This is a sampled gauge average rather than a verification-count-weighted mean.
The first 16K-output EAGLE 3/1/4 case completed all four requests naturally at 38.30 output tokens/s and 23.63 ms median TPOT. Raw evidence is in eagle-314-c1-long-r1.tar.
The second 4K-output EAGLE 3/1/4 case completed all 16 requests at 39.28 output tokens/s and 25.58 ms median TPOT, with eight natural stops. Recorded in eagle-314-c1-r2.tar.
Across three 4K-output C1 runs, EAGLE 3/1/4 averaged 38.48 output tokens/s, 16.3% below the original 1M non-speculative baseline. All 48 requests completed. Natural stops totaled 24/48 versus 21/48 on the original baseline. The matched 256K non-speculative control is still pending.

The third 16K-output run finished all four requests naturally at 40.27 output tokens/s. The next C8 workload crashed the overlap-enabled EAGLE 3/1/4 scheduler with a 24-versus-8 tensor shape mismatch. C16 through C256 did not run. The 5/1/6 handoff hit address already in use before initialization. That is a launch failure and does not test that configuration. Both logs and the completed 3/1/4 measurements are in eagle-314-256k-and-516-start.tar. KDA startup proceeded independently.

## KDA and KV pool tuning

The extra_buffer_lazy profile allocated the same 1,188 Mamba slots and raised the resolved running-request cap from 237 to 297. The KV pool fell from 2,012,672 to 1,990,912 tokens. Three matched C256 runs will measure how much of the higher cap translates into throughput.
All three KDA C256 runs completed. Throughput was 2,749.24, 2,809.51, and 2,819.68 output tokens/s. The three-run mean was 2,792.81. The last two averaged 2,814.60, 4.84% above the warm numeric baseline. All 671 sampled TP0 retraction readings were zero. Promote `extra_buffer_lazy` for C256 throughput under the revised 3% minimum.

The 0.82 static fraction with 160 Mamba slots, prefill graphs disabled, and 8,192-token chunks initialized with 3,367,680 KV tokens and cap 32. Exact chat inputs calibrated to 999,392, 1,048,000, and 1,032,192 tokens. The guard stopped the run at 94,562 MiB before exact capacity was verified. The matched 256K control finished. Both runs are archived in control-and-context.tar.gz. A 0.79 static fraction and 4,096-token chunk retry is queued behind EAGLE 5/1/6 with overlap off.

## Paused handoff

The matched 256K non-speculative control completed its C1 and C8–C256 workloads. The EAGLE 5/1/6 fallback with overlap disabled completed the first 4K- and 16K-output C1 cases at 24.82 and 24.24 output tokens/s. Its second C1 replicate was interrupted at wrap-up. No EAGLE configuration cleared promotion, and the end-to-end crossover remains an open question.

The 0.82 long-context profile completed one 128K and one 256K request with first-text times of 20.44 s and 51.66 s. It then crossed the VRAM guard, so the exact 1,048,576-position tests are still pending. The queued 0.79 static-fraction and 4,096-token-chunk retry was canceled before startup at wrap-up. Concurrent near-1M capacity and the larger-chunk trial are pending.

wrap-up-raw.tar.gz preserves the 608-entry experiment tree, including original datasets, calibrated prompts, startup and failure logs, guard readings, partial requests, and completed summaries. wrap-up-receipts.tar.gz supplements it with the scoped launch receipts and final EAGLE shutdown log. The remote experiment files remain available.
