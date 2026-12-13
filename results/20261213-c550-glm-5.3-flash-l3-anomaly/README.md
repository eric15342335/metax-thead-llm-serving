# GLM-5.3-Flash L3 cache anomaly on the production endpoint

Observed live on 13 December 2026, 06:06–06:20 server time, on the SGLang 0.5.21 server
started 12 December 13:28 (PID 3078062, 16 h 40 m uptime, 2,118 requests served). Read-only
inspection: `/metrics`, the server log, `/proc` thread sampling, the SGLang source under
`/root/maca-refresh/sglang-src`, and a read-only census of the L3 arena metadata
(`scripts` copied to `/root/l3_meta.py`, `/root/stall.sh`). The server was not restarted and
no configuration was changed.

## The anomaly

L3 (`SharedRAMHiCache` on `/dev/shm/hicache-l3-shm`) is **write-only in practice**.

| Direction | Measured over 16.6 h |
| --- | --- |
| Written to L3 | 9,158,528 tokens / 112 GB (`hicache_backup_tokens_total`, `hicache_backup_bytes_total`) |
| Live in L3 now | 142,039 KV pages = 9.09 M tokens = 53.6 GiB of a 366 GiB arena (14.7 % of slots) |
| Read back from L3 | **384 tokens** (`cached_tokens_total{cache_source="storage"}`, `prefetched_tokens_total`) |
| Successful prefetches | **1**, logged as `completed=384 matched=0 loaded=384 occupied=0` |

The write path is healthy: the arena census shows 96 % of occupied slots at generation 2
(written exactly once, no 4-way set collisions) and zero torn slots.

The read path is starved by two gates in `unified_radix_cache.py`, not by the backend:

1. **`prefetch_threshold = 256` tokens** (SGLang default; the profile's
   `hicache-storage-backend-extra-config` does not raise or lower it). An L3 lookup is only
   issued for the part of a prompt left *uncovered* by L1+L2. L1+L2 already answer 99.8 % of
   prompt tokens (`cache_hit_rate` 0.998; device 63.24 M + host 7.14 M of 67.59 M prompt
   tokens), so the uncovered tail is almost always the new user turn — under 256 tokens, and
   declined before any lookup. This is consistent with `storage_prefetch_unfulfilled_tokens_total`
   and `storage_prefetch_deferred_tokens_total` both being exactly 0 on all eight ranks: lookups
   are not missing, they are not being issued.
2. **The rate limiter** (`prefetch_rate_limited`, `prefetch_tokens_occupied >= 0.5 x host pool`)
   declines the rest during load spikes. The L2 host pool is 100 % full
   (`hicache_host_used_tokens` 4,568,000 of 4,568,064), so there is no slack.

`hicache_storage_pass_prefix_keys` is False (default) and is not set in the profile, so a
lookup can only be anchored on a prefix still present in the radix tree.

## Does it slow down decode?

**No, not measurably.**

- Per-thread CPU sampling of the TP0 and TP1 schedulers (20 s and 10 s windows) shows the
  backend's 8 worker threads per rank at 0.1 % CPU. The three busy threads per rank are
  SGLang's own: scheduler main loop ~100 %, second scheduler thread ~100 %, `AsyncEventsLoop`
  ~79 %. 243 threads in TP0; none of the hot ones belongs to L3.
- `hicache_backup_duration_seconds_sum` = 26.7 s over 2,989 backups across 59,760 s of serving
  = 0.045 % of wall time, and it runs off the scheduler thread.
- Write bandwidth is 112 GB / 16.6 h = 1.9 MB/s into tmpfs — noise against the measured
  3–5 TB/s per-GPU decode read bandwidth.
- `shared_ram_hicache.py` has no polling or spinning thread; it is a `ThreadPoolExecutor` plus
  `libc.memcpy` over seqlock-protected mmap slots.

## Does it slow down prefill?

**Only for a small minority of requests, and the cost is a queue wait, not L3 I/O.**

`--hicache-storage-prefetch-backend-policy wait_complete` holds a queued request while its
availability check is re-issued: `hicache_storage_prefetch_retry_poll_interval` 8 prefill
scheduling passes x `hicache_storage_prefetch_retry_max_attempts` 8. The waiting-queue head is
explicitly exempt (`pop_ready`: "A speculative miss must never delay the queue head").

- 60 of 2,118 requests (2.8 %) hit the cap, logged as `reissue cap reached ... attempts=8`.
- Time from `Receive` to the cap message for those 60: min 8 s, p50 43 s, p90 44 s, max 45 s,
  mean 38.1 s. **This is an upper bound, not an L3 cost**: the three cap bursts (12 Dec 13:32
  just after start, 16:46–16:48, 13 Dec 05:17–05:38) coincide with load spikes, and mean queue
  time across all requests is already 5.6 s (`queue_time_seconds_sum` 11,426 s / 2,048). The
  L3-attributable part is the retry pacing within that wait; it was not isolated, because
  isolating it needs a restart on the `-nol3` profile.
- The other 97.2 % of requests were never held: they were declined before a lookup
  (threshold gate), which costs one `batch_exists` call or none at all.

So: L3 currently buys 384 tokens of prefill saving and costs 53.6 GiB of tmpfs plus a
retry-pacing wait on 2.8 % of requests. It is dead weight, not a brake.

## Other findings on this endpoint

- **The served name does not match the weights.** `--served-model-name glm-5.3-flash-w8a8-int8-v3`
  but `--model-path /root/deepseek-w8a8/model-ram-glm-5.3-flash-w8a8-int8-v2-sglang-20261209-144440`.
  The endpoint advertises v3 and serves the v2 checkpoint.
- **Duplicated flags.** The generic and profile argument lists both set
  `--hicache-write-policy`, `--cuda-graph-bs-decode`, `--mamba-ssm-dtype`,
  `--default-chat-template-kwargs`, `--speculative-num-steps` and
  `--speculative-num-draft-tokens`; argparse keeps the last, so the effective spec setting is
  steps 3 / draft tokens 4 (confirmed by `spec_num_steps` 3, `spec_num_draft_tokens` 4) and the
  earlier `--speculative-algorithm NEXTN --speculative-num-steps 2` values are dead.
- `Unsupported element_size = 528 for JIT HiCache kernel` on all 8 ranks: the JIT host/device
  transfer kernel does not support the INT8 KV page layout, so L2 transfers use the fallback
  path. `NPU HiCache Mamba state transfer mode: sync torch fallback` likewise.
- `hicache_dropped_tokens_total` = 23,936 on one rank, 0 on the others; `backuped_tokens_total`
  is 9.51 M on TP0 against 6.49 M on TP1–TP7.
- Container RAM 869 of 1,399 GiB; `/dev/shm` 68 G used of 1.4 T; MemAvailable 409 GiB.

## KV Cache Table

| Tier | Backing | Capacity (KV tokens) | Live Used (KV tokens) | Footprint / Notes |
| --- | --- | --- | --- | --- |
| L1 (HBM) | 8x C550, INT8 KV | 710,400 | 188,864 (0.27 usage) at 11 running req | 4.80 GB KV + 0.44 GB indexer per card; `mem-fraction-static` 0.82, 64,135 of 65,536 MiB used |
| L2 (Host Pinned) | host RAM, `hicache-ratio` 7 | 4,568,064 | 4,568,000 (100 %) | 28.94 GB KV + 31.06 GB Mamba + 7.24 GB indexer per rank |
| L3 (`SharedRAMHiCache`, `/dev/shm/hicache-l3-shm`) | tmpfs, 4-way set-assoc | 969,136 pages x 64 = 62.0 M (KV arena, 366 GiB); indexer arena 91 GiB | 142,039 pages = 9.09 M | 53.6 GiB KV + 13.4 GiB indexer resident (68 G on disk); sparse files 393 GB + 97 GB apparent |
| Total Pool | | ~67.3 M | ~13.8 M | |

Live prefill hit breakdown: `cache_hit_rate` 0.9979, `device_hit` 63,238,208,
`host_hit` 7,137,536, `storage_hit` 384, `input` 67,594,313 prompt tokens.

## Speculative Decoding Table

From 19,740 TP0 decode lines over the whole 16.6 h log. The workload never exceeded 11
concurrent requests, so BS 16/32/64 have no samples despite being captured as CUDA graphs.

| Batch Size (#running-req) | Samples (n) | Mean accept_len | Mean accept_rate | Mean agg tok/s | Per-stream tok/s | Peak agg tok/s |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 15,704 | 2.51 | 0.59 | 82.8 | 82.8 | 221.0 |
| 2 | 2,287 | 2.63 | 0.62 | 145.5 | 72.8 | 263.5 |
| 3 | 281 | 2.66 | 0.61 | 170.4 | 56.8 | 412.8 |
| 4 | 363 | 2.60 | 0.58 | 233.9 | 58.5 | 347.7 |
| 5 | 219 | 2.37 | 0.68 | 227.1 | 45.4 | 441.2 |
| 6 | 424 | 2.35 | 0.68 | 278.6 | 46.4 | 471.4 |
| 7 | 183 | 2.31 | 0.66 | 264.3 | 37.8 | 470.0 |
| 8 | 96 | 2.31 | 0.66 | 291.0 | 36.4 | 498.9 |
| 9 | 45 | 2.47 | 0.73 | 314.1 | 34.9 | 624.9 |
| 10 | 29 | 2.53 | 0.77 | 294.8 | 29.5 | 555.3 |
| 11 | 20 | 2.56 | 0.78 | 327.8 | 29.8 | 682.0 |
| 16, 32, 64 | 0 | - | - | - | - | - |

Active config: `spec_num_steps` 3, `spec_num_draft_tokens` 4, adaptive NEXTN with
`--speculative-adaptive-config models/glm-5.3-flash-adaptive-spec.json`, eagle topk 1,
`--enable-linear-replayssm-spec`. `spec_verify_calls_total` is not exported by this build;
`cuda_graph_passes_total{mode="decode_cuda_graph"}` is 191,832 against 3,196 prefill passes.
`spec_cap_length` and `spec_block_accept_length` are 0.
