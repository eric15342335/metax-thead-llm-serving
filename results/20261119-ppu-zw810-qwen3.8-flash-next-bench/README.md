# What the PPU-ZW810 can actually do: measured, not guessed

**When:** 20 Nov 2026, 00:44–00:49 (HKT), on 4 idle cards (the inference server was stopped first)
**What:** Alibaba PPU-ZW810, 96 GB each, 72 SMs, 64 MB L2 cache, PyTorch 2.13 (PPU build)
**Why:** our earlier efficiency estimates used spec-sheet numbers. These are our own measurements.

## TL;DR

- **The card is much faster than the slide deck we had.** BF16: **407 TFLOP/s** measured vs 123 claimed. INT8: **~668 TOPS** vs 246 claimed.
- **Memory bandwidth: ~2.09 TB/s** in a copy test, **~2.0 TB/s** when reading model weights for one user. That's ~72–76% of Alibaba's 2,765 GB/s spec, which is normal for real kernels.
- **vs. the MetaX C550 we tested in October:** 1.6× the BF16 compute, 1.8× the memory bandwidth.
- **The big insight: for one user, the cards mostly wait on each other, not on memory.** One token needs ~96 syncs between the 4 cards, at ~75 µs each, which adds up to roughly 7 ms. Reading the weights takes only ~0.8 ms.
- **Card-to-card links are uneven.** Some pairs move ~88 GB/s, others ~43 GB/s.

## Per-card results (all 4 cards within 1% of each other)

| Test | Result | Notes |
| --- | --- | --- |
| BF16 matmul (8192²) | **406.5–407.4 TFLOP/s** | |
| FP16 matmul | 405.1–406.7 TFLOP/s | |
| FP32 matmul | 107.6–107.8 TFLOP/s | TF32 was turned off in PyTorch, but the card may still use a faster internal format; not a certified FP32 number |
| INT8 matmul (4096 × 8192 × 16384) | **666–669 TOPS** | Could go higher at larger sizes; we didn't push further |
| Memory copy (1 GiB, read + write counted) | **2,086–2,093 GB/s** | 75.6% of the 2,765 GB/s spec |
| Memory fill (write only) | 1,864–1,879 GB/s | |
| Reading weights for 1 token (BF16, 256 MiB weight) | **~2,000 GB/s** | Closest test to single-user decoding |
| PC → card (pinned) | 44–45 GB/s | PCIe Gen5 x16 |
| Card → PC (pinned) | 56.2 GB/s | |

**Odd result:** INT8 on a plain square 8192² matrix ran at only 0.19 TOPS. That's a memory-layout problem in our test (the second matrix wasn't column-major, which `torch._int_mm` wants), not the card. With the right layout, INT8 hits 666+ TOPS. vLLM uses its own INT8 kernels (DeepGEMM), not this path.

## How batch size changes things (one card, 256 MiB weight)

| Users (rows) | BF16: time / weight-read speed / compute | INT8: time / weight-read speed / compute |
| --- | --- | --- |
| 1 | 134 µs / 2,000 GB/s / 2 TF | not supported (needs > 16 rows) |
| 8 | 152 µs / 1,770 GB/s / 14 TF | not supported |
| 32 | 166 µs / 1,620 GB/s / 52 TF | 106 µs / 1,270 GB/s / 81 TOPS |
| 128 | 188 µs / 1,420 GB/s / 182 TF | 117 µs / 1,150 GB/s / 293 TOPS |
| 256 | 216 µs / 1,245 GB/s / 318 TF | 138 µs / 970 GB/s / 498 TOPS |
| 1,024 | 746 µs / 360 GB/s / 368 TF | 464 µs / 290 GB/s / 592 TOPS |
| 4,096 | 2,710 µs / 99 GB/s / 406 TF | 1,647 µs / 82 GB/s / 667 TOPS |

**How to read it:** going from 1 to 256 users only makes the step 1.6× slower (134 → 216 µs) but does 256× the work. That's why batching is nearly free up to a few hundred users. Past ~1,000 the card runs out of compute, and time starts growing with batch size.

## Card-to-card copies (1 GiB)

| From → to | Speed | `ppu-smi topo` says |
| --- | --- | --- |
| 0 ↔ 3, 2 ↔ 3 | **84–90 GB/s** | SYS (through the CPU) |
| 0 ↔ 1, 0 ↔ 2, 1 ↔ 2, 1 ↔ 3 | **42–45 GB/s** | ICN (direct link) |

**The surprise:** the pairs labelled "through the CPU" were about **2× faster** than the direct ICN pairs. ~43 GB/s fits one ICN link (Alibaba quotes 50 GB/s per link). 88 GB/s is above what one PCIe Gen5 x16 link can carry (~63 GB/s), so the copy is probably using more than one path. We don't know the routing for sure. Card 3 also sits on the other CPU socket (NUMA node 2–3; cards 0–2 are on 0–1).

## All 4 cards syncing (all-reduce, BF16)

| Message size | Median time | Bus bandwidth |
| --- | --- | --- |
| 5 KB (one token's hidden state) | **72–80 µs** | 0.1 GB/s |
| 40 KB | 70–73 µs | 0.9 GB/s |
| 320 KB | 106–115 µs | 4.6 GB/s |
| 1 MiB | 117–124 µs | 13 GB/s |
| 8 MiB | 368–376 µs | 34 GB/s |
| 64 MiB | 2.4 ms | 41.6 GB/s |
| 256 MiB | 9.5 ms | **42.2 GB/s** |

Small syncs cost a fixed ~70 µs no matter how little data they carry. That's the number that matters for single-user speed.

## What this means for Qwen3.8-Flash-Next (TP4 on these 4 cards)

Model per generated token: ~6 B active parameters, so **~6.5 GB read** and **~12 GFLOP** (estimated from the config; excludes attention over the context).

### Where one user's ~10 ms per token goes

| Part | Estimate |
| --- | --- |
| Reading weights (6.5 GB ÷ 4 cards ÷ 2.0 TB/s) | **~0.8 ms** |
| ~96 card syncs (2 per layer × 48 layers) × ~75 µs | **up to ~7 ms** |
| Everything else (kernel launches, routing, sampling) | the rest |
| **Measured on 17 Nov** | **9–13 ms (~109 tok/s)** |

The sync figure is an upper bound. Our test goes through Python and NCCL with a full device sync. vLLM runs the step as a captured graph and may use a faster custom all-reduce. Even so, **syncing between cards, not memory, is the most likely bottleneck for a single user.** Ways to speed up one user: fewer cards per model (the 220 GB checkpoint needs at least 3 cards, so that's hard), faster all-reduce kernels, or speculative decoding with the model's MTP layer (more tokens per sync).

### Updated ceilings (measured numbers replace the spec sheet)

| Scenario | Limit | Ceiling | We measured | % of ceiling |
| --- | --- | --- | --- | --- |
| **1 user** | memory: 4 × 2.0 TB/s ÷ 6.5 GB | ~1,230 tok/s | 109 tok/s | **~9%** |
| **256 users** | memory: nearly all experts read each step (~125 GB) | ~16,400 tok/s | 5,839 tok/s | **~36%** |
| **Huge batch** | compute: 4 × 668 TOPS ÷ 12 GFLOP | ~222,000 tok/s | n/a | n/a |
| **Real traffic, 19 Nov** | compute used | 2,672 TOPS | ~29 TOPS | **~1.1%** |

- **Compute only becomes the limit above ~3,500 users at once** (where 125 GB per step at 8 TB/s equals 4.5 µs of compute per token). Our server caps at 256, so **this model on this hardware is always memory- or sync-bound in practice.**
- **Why 256 users reach only ~36%:** 256 users × 10 experts each, spread over 512 experts, means each expert sees only ~5 tokens per step. That's tiny matrices, and the table above shows tiny batches read memory at well under peak speed.

## How this was measured

- Tools (extended this session, both pass `tools/quality/check.ps1`): [`benchmark.py`](../../projects/server-audit/benchmarks/benchmark.py) SHA-256 `ca0f9ac4bcd8532f0c2b5a4e98b4a8e0c2f28eeff72596ebfd6ca80a6c4280e3` and [`collective.py`](../../projects/server-audit/benchmarks/collective.py) SHA-256 `584a020a65154c28c1a606b41e28a2172bd06a69adb7d1a1c724ab69aaa1d4d9`. With no extra flags they behave exactly like the October audit versions.
- Per card: `benchmark.py --gpu N --buffer-mib 1024 --gemm-size 8192 --gemm-dtypes float32,float16,bfloat16,int8 --skinny-rows 1,8,32,128,256,1024,4096 --peer`. Median of 7 runs after 2 warmups, device synced around each run. All-ones inputs, every output checked.
- All-reduce: `torch.distributed.run --nproc-per-node=4 collective.py --iters 50 --sizes 5120,…,268435456`, BF16. Bus bandwidth uses the NCCL convention (× 2(n−1)/n). NCCL 2.27.3 as shipped with the PPU PyTorch.
- Runtime: `/opt/qwen38-vllm-20261022/venv` with its `isolated-env.json`. The full run script is `raw/run.sh`.
- Raw JSON, logs, `ppu-smi` before/after and `topo.txt` are in `raw/` (git-ignored); hashes are in `../../raw-files.sha256`.
- Spec references: [Alibaba PPU page](https://help.aliyun.com/en/document_detail/2864586.html) (2,765 GB/s, 810E model); October MetaX C550 numbers from `server-audit/report.md`.
- Live-traffic numbers: [probe-20261119-185153](../20261119-ppu-zw810-qwen3.8-flash-next-live-probe/README.md). Single-user and 256-user speeds: [bench-20261117-181304](../20261117-ppu-zw810-qwen3.8-flash-next-bench-1813/README.md).
