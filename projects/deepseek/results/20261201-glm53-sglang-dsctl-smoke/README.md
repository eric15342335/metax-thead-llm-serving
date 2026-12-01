# GLM-5.3-Flash under SGLang through dsctl.sh, smoke test

First run of the `glm-5.3-flash-w8a8-int8-v2-sglang` profile through `dsctl.sh` on 8x MetaX C550
(SGLang 0.5.19, MACA 3.10.1). The checkpoint is `glm-5.3-flash-w8a8-int8-v2`, the converted Orca
(uncensored) W8A8 weights. Times are the server's clock (UTC), 30 November 2026.

## Results

| Step | Result |
| --- | --- |
| `status` with a server already running | Found the existing RAM copy of `glm-5.3-flash-w8a8-int8-v2` (READY, started without `python -u`) and showed `sglang:num_running_reqs` and `sglang:num_queue_reqs` |
| `stop` of that server | Found 10 processes (launcher, 8 `sglang::scheduler_TP*`, `sglang::detokenizer`), stopped in 8 s; GPU memory back to 859 MiB per card |
| `start` | Reused the RAM copy; ready after 240 s |
| `test` | `"content":"258"`, PASS |
| Server log | `max_total_num_tokens=482432`, 4.56 GB free per GPU after graph capture, context 1,048,576; SGLang disabled prefill CUDA graphs itself ("incompatible with multimodal model") |
| `stop` | 10 processes, 8 s, 859 MiB per card |
| `DCP_SIZE=8 start` | Ready after 145 s; `DCP enabled, dcp_size=8`, `max_total_num_tokens=2040320`, 4.17 GB free per GPU |
| `DCP_SIZE=8 test` | PASS |
| One 999,380-token retrieval prompt with `DCP_SIZE=8` | **Failed.** Prefill ran at about 5,700 tokens/s until 18:41:26, 249,833 tokens in, then made no progress. At 18:48:32 the scheduler watchdog (`watchdog_timeout=300`) fired on every rank and the server exited. The KV pool still had 1,782,272 of 2,040,320 tokens free, so this was a hang, not a memory shortage. No answer was produced. |

After the failure the GPUs were back at 858 MiB per card and the RAM copy stayed READY.

The earlier `DCP_SIZE=8` launch on the same host (`earlier-dcp8-20261130.log`) also reached
`max_total_num_tokens=2040320` but served only four 64-token requests, so it never tested a long
prompt.

## DCP hang diagnosis

`dcp-diag.sh` is the one-off script these runs used; `lib/longctx_probe.sh` replaced it and is what
to run now ([how](../../../metax-runtime/patches/README.md#when-a-long-prompt-stops-making-progress)).
`dcp-diag.sh` (run from the server's `/root/deepseek-w8a8`, log `dcp-diag.log`) started the profile
with `DCP_SIZE=8` and sent one retrieval prompt per target. It treated 60 s without a new prefill or
decode log line as a hang. It then read GPU utilization three times and sent SIGABRT to each
scheduler in turn, 3 s apart, so SGLang's `faulthandler` printed each rank's Python stack. py-spy
cannot do this here: the container lacks `CAP_SYS_PTRACE` and `ptrace_scope` is 1, so py-spy 0.4.4
(installed under `tools/py-spy`) gets "Permission denied", and so does SGLang's own watchdog dump.

| Prompt tokens | Result |
| ---: | --- |
| 128,264 | Correct: all three records (`RIVER-8427`, `CEDAR-5193`, `ORBIT-2068`); first token after 25.5 s |
| 256,117 | Hung with 6,284 tokens left, so after 249,833 tokens of prefill |
| 999,380 (repeat) | Hung with 749,547 tokens left, so after 249,833 tokens of prefill |

The hang is deterministic. All three hangs, counting the first 999,380-token run, stopped after
exactly 249,833 prefilled tokens, while prefilling the 4,096-token chunk that would end at 253,929.
During each hang all 8 GPUs showed 100% utilization. All 8 ranks were waiting at the same line,
`sglang/srt/layers/attention/linear/kda_backend.py:745` in `forward_extend`, which is
`int(query_start_loc[-1])`, a GPU-to-CPU read that waits for all queued GPU work. So some GPU kernel
queued before that point runs forever. The Python stack cannot show which one.

Two follow-up runs with the same 256,117-token prompt (`dcp-diag2.log`):

| Run | Result |
| --- | --- |
| Without `DCP_SIZE` | Correct: all three records; first token after 43.3 s |
| `DCP_SIZE=8`, `MACA_LAUNCH_BLOCKING=1`, `CUDA_LAUNCH_BLOCKING=1`, `--disable-cuda-graph` | Same chunk (6,284 tokens left). Every rank's runtime reported `kernelName: set_mla_kv_buffer_kernel_norope`, `trapType: Xnack Error/ATU Fault(0x8)`, an out-of-range memory write, and the server exited |

Both runtime libraries (`libmcruntime.so`, `libmxc-runtime64.so`) contain the string
`MACA_LAUNCH_BLOCKING`, and the CUDA compatibility layer `libruntime_cu.so` also contains
`CUDA_LAUNCH_BLOCKING`; that is why both were set. `--disable-cuda-graph` only kept graph capture
out of the way. The failing chunk is a prefill, which runs without graphs anyway. The run produced
no speed numbers.

### Cause

The hang needs DCP, and the faulting kernel is SGLang's MLA cache write. In this install's
`sglang/kernels/ops/kvcache/mla_buffer.py`, `set_mla_kv_buffer_kernel` handles DCP: it keeps only
the slots that belong to this rank (`loc % DCP_WORLD_SIZE == DCP_RANK`) and divides the slot by the
DCP size (`safe_loc // DCP_WORLD_SIZE`). `set_mla_kv_buffer_kernel_norope`, which
`set_mla_kv_buffer_triton` uses when there is no separate rope part, does neither. It writes every
token at its undivided slot number. The caller, `MLATokenToKVPool.set_mla_kv_buffer` in
`sglang/srt/mem_cache/memory_pool.py`, says "loc is widened under DCP; the kernel divides by the
world size itself", and only the first kernel does.

With `DCP_SIZE=8` the log allocates this cache with 255,040 slots per GPU, which is 2,040,320
divided by 8. The undivided slot numbers run past that size at about 250,000 tokens, which matches
the point where every long prompt failed. Without synchronous launches the bad write left the GPUs
spinning instead of raising the error.

Not explained: how the 128,264-token prompt answered correctly with DCP when this kernel writes
every token to every rank at undivided slots. The readers may use the same undivided slots for this
cache, in which case DCP saves no memory for it. That was not checked.

### Patch

Upstream has the same bug as sgl-project/sglang#36886. That issue was closed for inactivity, and
upstream `main` still has the unpatched kernel. The fix, sgl-project/sglang#36989, was closed
without merging. It shards the write and also changes the read side: owner-rank page tables for
decode and verify, a prefix gather for sparse extend, and an index-K cache sized to the full virtual
slot space. Its port to this wheel is `projects/metax-runtime/patches/sglang-dcp-norope-kv.diff`.
It was applied on the server with `patch -p1 -b`, which keeps each original as `.orig`.

| Run with the patch and `DCP_SIZE=8` | Result |
| --- | --- |
| `GPU_MEM_UTIL=0.78` | Started with 2,040,320 tokens and 1.75 GB free per GPU (4.17 GB before the patch). The first 128,264-token prefill chunk with a prefix failed: MCCL could not allocate 8 MB for the all-gather (`Maca failure 'out of memory'`) |
| `GPU_MEM_UTIL=0.74`, startup | 1,109,504 tokens (138,688 per GPU), 5.30 GB free per GPU; `test` PASS |
| `GPU_MEM_UTIL=0.74`, 128,264 tokens | Correct, first token after 25.6 s |
| `GPU_MEM_UTIL=0.74`, 256,117 tokens | Correct, first token after 43.1 s (hung before the patch) |
| `GPU_MEM_UTIL=0.74`, 999,380 tokens | Out of memory after 647,145 prefill tokens: "Tried to allocate 2.51 GiB", 1.58 GiB free on every GPU |

Two read-only reviews of the patch (GPT-6.2 Astra at medium effort, Fable 5.2) agree on these
points:

- The index-K cache is 448 slots short. `IndexKeyCache` allocates `(8S + 64 + 1) // 64` pages of
  64 tokens, while the allocator hands out 512-token pages up to slot `(N + 1) * 512 - 1` for
  `S = 64N`, which needs `8N + 8` pages. This was confirmed in the code. The upstream PR has the
  same formula.
- Each prefill chunk gathers the whole prefix onto every GPU twice per layer. `forward_mla.py`
  already fills `attn_dcp_metadata.dcp_kv_buffer`, and the patch's extend path gathers again. The
  copy grows with the prefix, which matches the 1M out-of-memory error.
- The index-K cache now costs 8 times as much per GPU. That explains the lost headroom at 0.78
  and the halved token capacity at 0.74.
- `move_kv_cache` still indexes the sharded cache with unsharded slot numbers. This only matters
  if speculative decoding relocates accepted tokens.
- A prefill with no prefix still issues a zero-row all-gather, which a vendor comment says MCCL
  rejects. The runs here did not fail on it.

Both reviews also list defects in paths this profile does not use: INT8 MLA, TRT-LLM, FlashMLA,
HiSparse and MIXED mode. The Astra review is next to this file (`review-astra.txt`);
the Fable review is summarized here.

### Patch after the review fixes

The patch in `projects/metax-runtime/patches/` is the fixed version: the index-K cache is sized
`(size + page) * dcp - page`, the sparse extend path reuses the prefix KV that
`forward_absorb_prepare` already gathers instead of gathering it again, and the paths with no DCP
read side now refuse to start or raise instead of reading the wrong rows. Chain log
`dcp-fixed-20261130.log`, server log `sglang-fixed-patch.log`, results in `fix-*`.

| Run with the fixed patch, `DCP_SIZE=8`, `GPU_MEM_UTIL=0.74` | Result |
| --- | --- |
| Startup and `test` | Ready after 140 s, PASS |
| 128,287 tokens | Correct, first answer after 26.0 s |
| 256,140 tokens | Correct, 43.4 s (hung before the patch, 43.3 s without DCP) |
| 2 x 64,076 tokens concurrently | Both correct, 21.4 s for the pair, 5,997 input tokens/s |
| 999,380 tokens | Out of memory after about 635k prefill tokens, in the DSA indexer rather than in the DCP code: `deep_gemm` `int8_mqa_logits` asked for 2.46 GiB with 1.52 GiB free. The KV pool was 58% used, so the pool was not the limit |

The 1M allocation is about `chunked_prefill_size x prefix_length` bytes, so lowering
`MAX_BATCHED_TOKENS` from 4096 is the next thing to try for prompts past roughly 650k. That is a
memory budget, not a correctness defect.

## Not done

- No concurrency benchmark through `dsctl.sh`; throughput is taken from the evidence run.
- The patch does not yet serve 1M tokens. The index-K size and the duplicate prefix gather are
  fixed; the prefill memory budget is not.
- The log shows the runtime's mcoplib was built for MACA 3.9 and warns about the MACA 3.10
  mismatch. Nothing points to it as the cause.

## Server setup on this host

`dsctl.sh`, `server.env`, `models/`, `ram_stage.py`, `server-packages.sh` and `lib/` were copied with
`lib/xfer.sh` instead of `bootstrap.sh`, to avoid uploading the 369 MB vLLM runtime bundle this test
does not use. `scripts/server-packages.sh` ran with `ALLOW_DEPENDENCY_UPGRADES=1`. It installed 186
packages and upgraded three, none of them MACA, KMD or kernel packages
(`apt-plan.txt`, `apt-after-versions.txt`):

| Package | Before | After |
| --- | --- | --- |
| libncurses6 | 6.3-2ubuntu0.1 | 6.3-2ubuntu0.3 |
| libncursesw6 | 6.3-2ubuntu0.1 | 6.3-2ubuntu0.3 |
| libtinfo6 | 6.3-2ubuntu0.1 | 6.3-2ubuntu0.3 |

## What came next

This folder ends at the fixed patch serving 256k. The full picture — the 576,000-token ceiling,
seven concurrency sweeps, speculative decoding on against off, both prefix-cache tiers measured,
and why HiCache cannot run under DCP — is in
[20261201-glm53-c550-sglang-dcp-hicache](../../../glm/evidence/20261201-glm53-c550-sglang-dcp-hicache/README.md).

## Tools

Git commit `c153759aff9bcd9c247167128bd37759e952ad03` plus the uncommitted `dsctl.sh` changes that
add `ENGINE=sglang`, match `sglang::` processes and accept RAM keepers started without `-u`.

The long prompt came from `lib/bench_matrix.py`, run on the server:

```
python bench_matrix.py --output <dir> --short-levels "" --context-source rfc9293.txt \
  --context-targets 1000000 --context-levels 1 --context-requests 1
```

Server logs, the generated prompt, Prometheus snapshots and telemetry are next to this file and
git-ignored.
