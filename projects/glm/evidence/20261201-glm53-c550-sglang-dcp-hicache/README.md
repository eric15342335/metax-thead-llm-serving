# GLM-5.3-Flash on 8x C550: long context, prefix caching, and what they cost

1 December 2026. SGLang `0.5.19+512ddff883.maca3.10.1.13` on 8 MetaX C550, MACA 3.10.1, with
`patches/sglang-dcp-norope-kv.diff` applied. Model: GLM-5.3-Flash W8A8 INT8 v2.

## Run this

```
MODEL=glm-5.3-flash-w8a8-int8-v2-sglang DCP_SIZE=8 GPU_MEM_UTIL=0.74 ./dsctl.sh start
```

That is configuration A. It serves prompts up to 576,000 tokens and 1,380 output tokens/s at 128
concurrent clients. It has no prefix cache. Its own sweep is
[charts/concurrency.png](charts/concurrency.png).

For repeated long prompts at up to 52 clients, add `RADIX=1 MAX_MAMBA=264`. A repeat read of a
128k prompt then costs 0.75 s instead of 20.69 s.

Do not set `HICACHE_RATIO` together with `DCP_SIZE`. It crashes. Section 4 says why.

## 1. How long a prompt works

Every length below was answered with three records planted at 10%, 50% and 90% of the prompt, and
every answer was correct.

| Prompt tokens | First answer | Input tokens/s |
| ---: | ---: | ---: |
| 128,287 | 26.0 s | 4,934 |
| 256,140 | 43.4 s | 5,902 |
| 320,000 | 61.9 s | 5,169 |
| 384,000 | 68.4 s | 5,614 |
| 448,000 | 81.5 s | 5,497 |
| 512,000 | 95.0 s | 5,388 |
| 576,000 | 115.0 s | 5,007 |
| 635,000 | out of memory in the DSA indexer | — |

Prefill runs at about 5,300 tokens/s whatever the length. The failure at 635k is memory, not time.
Set `--context-length` to 576000: tested, with 59,000 tokens of margin below the first failure.

Earlier attempts to reach 1,048,576 failed three ways and are not worth retrying: chunk 4,096 ran
out of memory at 635k, chunk 2,048 at 768k, chunk 1,024 took a segmentation fault at 792k. Smaller
chunks also cost prefill speed (5,290, 3,918 and 2,820 tokens/s), so 4,096 stays.

## 2. Throughput, and where the knee is

Warmup then levels 1, 2, 4, 8, 16, 32, 48, 64, 96 and 128, two waves, 512 output tokens per
request. No run preempted or retracted a request. Full tables in
[charts-all/tables-all.md](charts-all/tables-all.md).

| Clients | A, spec on | A, spec off | Radix 132 | Radix 264 | Radix 396 | Host cache |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 86 | 57 | 86 | 84 | 84 | 87 |
| 2 | 148 | 103 | 149 | 145 | 148 | 150 |
| 4 | 262 | 187 | 253 | 263 | 257 | 263 |
| 8 | 423 | 342 | 433 | 423 | 428 | 443 |
| 16 | 634 | 553 | 603 | 644 | 631 | 705 |
| 32 | 866 | 811 | 724 | 852 | 840 | 863 |
| 48 | 866 | 901 | 738 | 945 | 871 | 918 |
| 64 | 1,088 | 1,217 | 740 | 913 | 1,083 | 912 |
| 96 | 1,238 | 1,492 | 727 | 955 | 1,046 | 877 |
| 128 | 1,380 | **1,687** | 734 | 963 | 1,066 | 896 |

Output tokens/s, counting all output tokens over the level's wall-clock time.

Every run that caches prefixes stops climbing somewhere between 32 and 64 clients and stays
there. Only the two without a cache keep rising to 128. Section 3 says why: a cached request
holds about 3 Mamba state slots instead of 1, and the scheduler stops admitting past that.

Time to first token, same runs:

| Clients | A, spec on | Radix 132 | Radix 264 | Radix 396 | Host cache |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 0.47 s | 0.86 s | 0.48 s | 0.48 s | 1.15 s |
| 48 | 0.53 s | 16.19 s | 0.55 s | 0.55 s | 12.77 s |
| 64 | 0.57 s | 21.26 s | 1.95 s | 0.60 s | 17.33 s |
| 96 | 0.81 s | 40.88 s | 25.52 s | 1.98 s | 34.62 s |
| 128 | 0.91 s | 69.90 s | 31.99 s | 7.95 s | 56.34 s |

The wait is where the cap hurts. Radix 132 goes from 0.86 s to 16.19 s between 32 and 48
clients; Radix 264 holds until 64 and Radix 396 until 96. Each doubling of slots moves the cliff
one level right and costs KV pool, which section 3 prices.

### Speculative decoding wins below 48 clients and loses from 48 up

| Clients | NEXTN | No spec | Winner |
| ---: | ---: | ---: | --- |
| 1 | 86 | 57 | NEXTN, by 1.51x |
| 2 | 148 | 103 | NEXTN, by 1.44x |
| 4 | 262 | 187 | NEXTN, by 1.40x |
| 8 | 423 | 342 | NEXTN, by 1.24x |
| 16 | 634 | 553 | NEXTN, by 1.15x |
| 32 | 866 | 811 | NEXTN, by 1.07x |
| 48 | 866 | 901 | no spec, by 1.04x |
| 64 | 1,088 | 1,217 | no spec, by 1.12x |
| 96 | 1,238 | 1,492 | no spec, by 1.21x |
| 128 | 1,380 | 1,687 | no spec, by 1.22x |

NEXTN runs 2 steps, top-k 1, 3 draft tokens. It goes flat between 32 and 48 clients, 866 then 866,
while the run without it climbs 811 to 901 straight through. The first sweep used levels 1, 8, 32,
64 and 128, so it sampled neither 48 nor the flat step, read 799 against 797 at 32 and called that
the crossing. The crossing is at 48.

The KV cache is what moves: 1,131,520 tokens with NEXTN against 2,913,792 without it, because
dropping the draft model frees its weights and pools into the cache.

Decode speed, as 1 ÷ median time per output token: 89.0 tokens/s per request at 1 client with
NEXTN, 11.3 at 128. Without it, 57.8 and 13.5. The two meet at 48 clients, where both read
19 tokens/s.

Chart: [charts-spec/concurrency.png](charts-spec/concurrency.png).

## 3. Prefix caching works, and it is capped by the Mamba cache

Both tiers were measured by reading one 128,276-token prompt four times: cold, again while its
pages are on the GPU, then after filler prompts pushed it out, with the server's own counters
around each read.

| Tier | Cold | Warm on GPU | After eviction | Host tokens held |
| --- | ---: | ---: | ---: | ---: |
| GPU only (`RADIX=1`) | 20.69 s | **0.75 s** | 19.20 s | 0 |
| Host, `write_through` | 20.01 s | 4.61 s | **1.22 s** | 808,256 |
| Host, `write_through_selective` | 19.66 s | 1.10 s | 18.13 s | 11,712 |

The GPU tier gives a 27x faster repeat and costs no KV capacity: the pool stays 1,131,520 tokens.
Its entry dies when the pool overflows. The host tier is what keeps hits alive past eviction, and
only `write_through` does so: `write_through_selective` backed up 11,712 tokens of shared prefix
and nothing else, so its reread was back to cold.

Host pool size, measured on the no-DCP configuration with `HICACHE_RATIO=2` over a 482,432-token
device pool: **964,928 tokens, 11.86 GB per rank, 94.9 GB of pinned host RAM** across the 8 ranks.
Host RAM was never the constraint; the server had 1,626 GB available. That probe ran before
`--context-length 576000` went into the profile; the same configuration now builds a 489,664-token
device pool, because a shorter declared context returns what `req_to_token` was holding. The host
pool is twice the device pool, so it scales with it.

### The cap

Turning on any prefix cache makes each request hold about 3 Mamba state slots instead of 1,
because `mamba_radix_cache_strategy=extra_buffer` keeps a state per cached prefix. The scheduler
then stops admitting requests. From the server's own decode lines:

| `--max-mamba-cache-size` | Running requests at 128 offered | `mamba num` |
| ---: | ---: | ---: |
| 132 | 26 | 78 |
| 264 | 52 | 156 |

Both sit at 59% Mamba occupancy, so the admitted batch is about **0.197 x slots**. 396 slots fits
78 requests, which is why its 64-client level nearly matches configuration A (1,083 against
1,088) and its 128-client level does not.

Slots are expensive. One slot costs 3,931 KV tokens:

```
pool = 1,131,520 - (slots - 132) * 3,931
```

264 slots predicted 612,628 and measured 612,864. 396 slots predicted 93,736 and measured 93,696.

| Slots | KV pool | Requests admitted | Longest prompt verified |
| ---: | ---: | ---: | ---: |
| 132 | 1,131,520 | 26 | 576,000 |
| 264 | 612,864 | 52 | 512,000 |
| 396 | 93,696 | 78 | not usable for long prompts |

So prefix caching, high concurrency and long context are three things and you get two. Above about
78 concurrent requests, prefix caching costs more than it returns. Chart:
[charts-mamba/concurrency.png](charts-mamba/concurrency.png).

## 4. HiCache under DCP does not work

Three attempts, each changing one knob:

| Configuration | Result |
| --- | --- |
| `DCP_SIZE=8 SPEC=0 HICACHE_RATIO=2 GPU_MEM_UTIL=0.74` | out of memory in the DSA indexer: 984 MiB wanted, 6.23 GiB free, 49.09 GiB held by PyTorch |
| the same at 0.68 | `IndexError: select(): index 1816 out of range for tensor of size [1816, 11, 1, 8448]` in `pool_host/dsa.py backup_from_device_all_layer` |
| the same at 0.60 | refused at startup: the weights leave no room for a KV cache below `--mem-fraction-static` 0.647 |

The `IndexError` is one row past the end of the host pool's page table, which is the same class of
unsharded-index bug as the device-side hang the patch fixes, on the host side. `buffer_only` mode
cannot avoid it: it requires a storage backend, and SGLang refuses storage backends under DCP.

The pool was not the cause. With `SPEC=0`, HiCache off and the same 0.74, the same 2,875,392-token
pool served 256,140 tokens correctly in 46.6 s at 5,294 input tokens/s. These three runs predate
`--context-length 576000`, which is why their pool figures sit below section 2's. Dropping speculative
decoding is what enlarges the pool 2.6x: the draft model's weights and pools are freed and the
static fraction goes to the KV cache.

## 5. Reproducing this

Everything here comes from three scripts that take their model settings from the profile only, so a
run cannot disagree with the configuration it claims to test.

```
bash lib/longctx_probe.sh --lengths 256000,512000 --out results/ceiling
(cd lib && python prefix_cache_probe.py --target 128000 --output ../results/prefix)
LEVELS=1,2,4,8,16,32,48,64,96,128 DCP_SIZE=8 GPU_MEM_UTIL=0.74 bash results/sweep.sh dcp-spec
```

`sweep.sh` in this folder is the third script, copied to `results/` on the server. It stops the
profile, starts it under the caller's environment, saves `/get_server_info`, runs one warmup wave
at 128 clients and then the sweep, and stops the server again.

`LEVELS` is the concurrency sweep; it defaults to 1,8,32,64,128, which is too coarse to find
where a curve bends. The ten above are the profile's `--cuda-graph-bs` list plus 48, and they stop
at 128 because `MAX_NUM_SEQS=128` caps running requests: past it the server only queues.

`longctx_probe.sh` starts the profile if it is down, checks each answer against the records in the
dataset's `manifest.json`, and says whether a stall is a Python exception or a kernel still running
on the device. Its offline test is `PYTHON=python bash lib/test_longctx_probe.sh`.

Charts are drawn on the PC: `python lib/plot_bench.py <run folders> --series LABEL ...`.

Per-request records, Prometheus snapshots and generated prompts are under `raw/`, which is
git-ignored.

## Profile knobs this run added

| Knob | Default | What it does |
| --- | --- | --- |
| `SPEC` | 1 | `SPEC=0` drops speculative decoding and enlarges the KV pool 2.6x |
| `RADIX` | 0 | `RADIX=1` keeps the GPU prefix cache instead of `--disable-radix-cache` |
| `MAX_MAMBA` | 132 | Mamba state slots. Raise it with `RADIX=1`; the KV pool pays |
| `HICACHE_RATIO` | unset | host prefix cache, as a multiple of the device pool. Not with DCP |
| `HICACHE_WRITE` | `write_through` | host write policy. `write_through_selective` keeps almost nothing |
