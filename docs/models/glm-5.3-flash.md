# GLM-5.3-Flash on MetaX C550

Serve GLM-5.3-Flash on eight MetaX C550 cards under SGLang 0.5.21 using profile `glm-5.3-flash-w8a8-int8-v3-sglang-nol3`. Every v3 profile still carries `STATUS=experimental`. Follow [the deployment runbook](../runbooks/deploy-glm.md) to launch `serve/c550/deploy.sh`, or set `PROFILE=NAME` to select another definition from `serve/c550/models/`.

The default profile runs tensor parallel 8 with `KV_DTYPE=int8`, `GPU_MEM_UTIL=0.81`, `MAX_MAMBA=320`, `CONTEXT_LEN=262144`, `SPEC=1`, `--mamba-max-states-per-path 2`, and high reasoning effort. It leaves DCP off and disables L3 storage.

* Leave `MACA_DIRECT_DISPATCH=1` unset. Inheriting it from a base image crashes CUDA graph warmup with an illegal memory access.
* Omit `MACA_GRAPH_LAUNCH_MODE=5`, which changed temperature-0 output.
* Inspect resolved CLI arguments for duplicates. Generic and profile wrappers both passed `--hicache-write-policy`, `--cuda-graph-bs-decode`, `--mamba-ssm-dtype`, `--default-chat-template-kwargs`, `--speculative-num-steps`, and `--speculative-num-draft-tokens`; argparse keeps the last value and silently dropped an earlier `--speculative-algorithm NEXTN --speculative-num-steps 2`.
* Every GLM-5.3-Flash profile answers to the unified request model id `glm-5.3-flash`, so the id does not tell v2, v3, DFlash2, or DSpark apart. Check `./dsctl.sh status` or the profile you started to know which checkpoint and engine are live. Before unified ids, one production endpoint advertised a v3 name while loading a staged v2 checkpoint.

## Speculative decoding and concurrency

Use DFlash2 or adaptive MTP at low concurrency, and disable speculation once concurrency reaches 32 clients. DSpark lost to plain decoding at every concurrency level across all workloads.

A four-way comparison on 13 December 2026 measured aggregate output tokens/s under `max_running_requests=64` with zero preemptions or retractions:

| Mode | Short: 1 / 8 / 32 / 64 | Coding: 1 / 16 / 64 | Agentic: 1 / 64 | Long-ctx TPOT p50 |
| --- | --- | --- | --- | --- |
| No speculation | [58.2 / 323.4 / 769.7 / 1,103.7](../../results/20261213-c550-glm-5.3-flash-nospec-b1-64/README.md) | [58.1 / 497.5 / 1,109.9](../../results/20261213-c550-glm-5.3-flash-nospec-coding/README.md) | [54.3 / 907.3](../../results/20261213-c550-glm-5.3-flash-nospec-agentic/README.md) | [18.1 ms](../../results/20261213-c550-glm-5.3-flash-nospec-b1-64/README.md) |
| MTP adaptive | [83.6 / 343.4 / 748.1 / 968.4](../../results/20261213-c550-glm-5.3-flash-mtp-b1-64/README.md) | [99.2 / 599.3 / 1,021.0](../../results/20261213-c550-glm-5.3-flash-mtp-coding/README.md) | [75.0 / 764.3](../../results/20261213-c550-glm-5.3-flash-mtp-agentic/README.md) | [9.4 ms](../../results/20261213-c550-glm-5.3-flash-mtp-b1-64/README.md) |
| DFlash2, block 8 | [92.1 / 328.8 / 544.9 / 613.5](../../results/20261213-c550-glm-5.3-flash-dflash2-b1-64-082/README.md) | [129.2 / 551.4 / 848.1](../../results/20261213-c550-glm-5.3-flash-dflash2-coding/README.md) | [80.1 / 613.2](../../results/20261213-c550-glm-5.3-flash-dflash2-agentic/README.md) | [8.4 ms](../../results/20261213-c550-glm-5.3-flash-dflash2-b1-64-082/README.md) |
| DSpark, gamma 8 | [55.2 / 208.6 / 347.4 / 370.7](../../results/20261213-c550-glm-5.3-flash-dspark-g8-b1-64-0.78/README.md) | [62.0 / 299.7 / 435.4](../../results/20261213-c550-glm-5.3-flash-dspark-g8-coding/README.md) | [44.1 / 300.1](../../results/20261213-c550-glm-5.3-flash-dspark-g8-agentic/README.md) | [37.1 ms](../../results/20261213-c550-glm-5.3-flash-dspark-g8-b1-64-0.78/README.md) |

Coding runs capped output at 512 tokens and agentic runs at 96 tokens. Single-client coding decode reached 142.6 tokens/s with DFlash2 versus 115.2 with MTP and 61.7 plain. On 32,010-token prompts, all four modes answered 4/4 correctly with 4.50 to 4.77 s TTFT p50.

* The four modes ran at unequal memory fractions, from 0.76 for plain and MTP up to the default budget for DFlash2, so throughput deltas include memory headroom.
* `spec_verify_calls_total` is not exported by this build.
* Profile `glm-5.3-flash-w8a8-int8-v3-sglang-dflash2` restricts `MAX_NUM_SEQS=4` and decode graphs to batch sizes 1, 2, and 4, compared to power-of-two graphs through 64 on the other v3 profiles.
* DFlash and DSpark drafts require `sglang-glm5next-final-layer-capture.diff`. Without it, capture index `end_layer` sits past the decoder loop, layer 44 of 45 is missing, and startup dies with `DFLASH target_hidden feature dim mismatch ... got shape=(34, 20480)`.
* Apply patches with `bash apply.sh <patch>` inside `serve/c550/patches/`. The script checks `sglang-version:` and enforces `--fuzz=0` so hunks cannot land quietly in wrong functions. Editable installs edit the source tree directly: patches survive restarts and vanish on image rebuilds.

## DCP and its patch

Keep DCP off on the current build. Any `--dcp-size` above 1 crashes before completing a forward pass because GLM-5.3-Flash forces the `dsa` attention backend, which returns one tensor where `forward_absorb_core` expects a tensor and an LSE from `flashmla`, raising `ValueError: not enough values to unpack (expected 2, got 1)`. Disabling CUDA graphs only pushes that crash to the first real decode, with or without speculation.

The SGLang 0.5.19 patch `sglang-dcp-norope-kv.diff` does not port cleanly, and both write-path bugs it fixed remain: `set_mla_kv_buffer_kernel_norope` takes no `DCP_RANK` or `DCP_WORLD_SIZE`, and `index_buf_size` still defaults to `size`.

* Unpatched DCP on that earlier build wrote past the 255,040 per-GPU slots, hanging prompts after 249,833 prefill tokens until the 300 s watchdog killed the server and crashing concurrent load with `Xnack Error/ATU Fault`. `dsctl.sh start` refuses DCP profiles until the patch check passes.
* Patched `DCP_SIZE=8` at memory fraction 0.74 raised capacity from 482,432 to 1,131,520 tokens and served prompts up to 576,000 tokens at roughly 5,300 input tokens/s.
* Even patched, 999,380 tokens OOMed in `int8_mqa_logits` after about 635,000 prefill tokens, memory fraction 0.78 broke an 8 MB MCCL all-gather, and combining DCP with host HiCache failed with device OOM or `IndexError` in host backup.

## Prefix caches

Prefix caching spans three tiers: L1 GPU radix cache controlled by `--mem-fraction-static`, L2 per-rank pinned host RAM, and optional L3 shared-RAM storage via `lib/shared_ram_hicache.py` and [its runbook](../runbooks/shared-ram-hicache.md).

* **GPU radix:** `RADIX=1` cut repeat 128k prefill from 20.69 s to 0.75 s at zero cache-token cost, while each active request holds about 3 Mamba state slots instead of 1. Admission stalls at 26 of 128 requests until the Mamba slot limit increases, and each slot costs 3,931 cache tokens.
* **Host L2:** The default profile sets `--hicache-size 60` GB per rank with `write_through_selective`. On `-nodcp-hicache`, `HICACHE_RATIO=11` passed startup while 12 and 16 failed. Every rank logs `Unsupported element_size = 528 for JIT HiCache kernel`, routing INT8 KV host transfers through the fallback path. Production telemetry also showed unexplained rank skew, with `hicache_dropped_tokens_total` at 23,936 on one rank and zero on the others.
* **Shared-RAM L3:** Sibling profile `glm-5.3-flash-w8a8-int8-v3-sglang` enables L3 via `--hicache-storage-backend dynamic` and `SharedRAMHiCache`, or file backing under `L3=file`. Over 16.6 hours of live traffic, L3 behaved as write-only storage: 9,158,528 tokens went in and 384 tokens came back in one prefetch. L1 and L2 answered 99.8 % of prompt tokens, leaving uncovered user turns below the 256-token `prefetch_threshold`, while a 100 % full L2 pool triggered the half-pool rate limiter.
* **L3 tail latency and eviction:** 2.8 % of requests hit the 8-attempt prefetch cap at 43 s p50 delay against a 5.6 s mean queue time. Sequential arena eviction drops KV and indexer pages independently, so losing one page breaks a long prefix match before the arena fills.
* **Scheduler hang recovery:** A 12 December 2026 hang pinned every scheduler at 99 % CPU with idle GPUs. Capture native stacks for every scheduler with `py-spy` before restarting, then fall back to the default no-L3 profile.

## Cache budget

Measured production capacity at the default memory fraction:

| Tier | Capacity | Footprint |
| --- | --- | --- |
| L1 GPU | 710,400 KV tokens | 4.80 GB KV, 0.44 GB indexer per card; 64,135 of 65,536 MiB used |
| L2 host, `hicache-ratio` 7 | 4,568,064 KV tokens | 28.94 GB KV, 31.06 GB Mamba, 7.24 GB indexer per rank |
| L3 shared RAM | 62.0 M KV tokens | 969,136 pages in 366 GiB KV and 91 GiB indexer arenas |

Keep roughly 50 GiB of container cgroup `memory.max` free once the staged checkpoint, L2, and L3 are full, and allocate the remainder to L3. The profile sets the total as `L3_GIB`, which `dsctl.sh` splits 230:57:33 into the shared KV arena, the shared indexer arena and one local pool per rank ([how](../runbooks/shared-ram-hicache.md#3-size-it)). It is 464 GiB for this model, which leaves about 57 GiB of `memory.max` free on 31070 and 50 on 31009 with L3 full (16 December 2026); `L3_GIB=551` gives the earlier 230 + 57 + 8 × 33. Two earlier approaches failed. Sizing before launch from a guessed process size broke on SGLang 1.0.0, whose processes held about 166 GiB against the 45 GiB guessed. Measuring the cgroup's free memory at runtime broke because the first rank to register fixed the size for all eight while the others were still allocating L2: on 15 December 2026 TP2 measured 648.7 GiB free and chose 576 GiB, and 93 s later TP7 saw 526.5 GiB and the start died. The backend still keeps `L3_HEADROOM_GIB` free when it checks each pool, so a stale `L3_GIB` is refused rather than served.

Startup checks both limits and aborts if either falls short: `/dev/shm` must fit `max_memory_gb` plus `extra_shared_memory_gb`, and host RAM must fit that sum plus ranks times `rank_local_memory_gb`. Arena files are sparse, consume RAM only as written, and survive restarts when size and header match.

## PPU-ZW810

Eight PPU-ZW810 cards served the W8A8 INT8 checkpoint with BF16 KV, TileLang DSA backends, and 1,048,576-token context on 22 November 2026. The promoted `extra_buffer_lazy` profile measured 46.3 output tokens/s at 1 client, 241.0 at 8, 725.0 at 32, and 1,145.6 at 64, with TPOT p50 rising from 21.5 ms to 45.0 ms.

Long-context runs at memory fraction 0.79 with 4,096-token chunks retrieved every planted record up to 1,048,000 tokens. Allocator reservation holds VRAM near 97.8 % from 256K to 1M, turning 95 % VRAM guards into false alarms.

Four-card runs on the newer SGLang build failed before serving, both plain and with EAGLE speculation. After allocating 256 Mamba slots and a 92,736-token BF16 KV pool, breakable prefill CUDA graph capture raised `AssertionError: warp_row_tiles must be greater than 16, got 8`. Adding `--disable-prefill-cuda-graph` moved the same assertion into decode capture.

Cold staging and cold graph compilation took about 14 minutes each. Copy and load run without integrity checks, by design.
