# DeepSeek V4 Flash on MetaX C550

## Current deployment

Serve [`serve/c550/models/deepseek-v4-flash-0731-w8a8.env`](../../serve/c550/models/deepseek-v4-flash-0731-w8a8.env).
It is the only DeepSeek profile marked `STATUS=validated`; every other profile in that folder is experimental or download-only.
Use `dsctl.sh` to start, stop, and test the server, following [the C550 serving runbook](../../serve/c550/README.md).

* **Stack:** Eight MetaX C550 64 GB cards, TP8, MetaX vLLM `0.28.0`, MACA `3.8.2.6`.
* **Request model id:** every DeepSeek V4 Flash 0731 profile answers to `deepseek-v4-flash-0731`; the earlier MetaX preview (`deepseek-v4-flash-w8a8`) answers to `deepseek-v4-flash-preview`. Quantization, engine and speculative decoding stay in the profile names.
* **Checkpoint:** `metax-tech/DeepSeek-V4-Flash-0731-W8A8`, revision `d657939f0fda8be6a8572339bc1e2b2db0a897ab`.
* **Envelope:** `MAX_MODEL_LEN=1048576`, `MAX_NUM_SEQS=384`, `GPU_MEM_UTIL=0.90`, BF16 KV cache, reasoning effort max by default.
* **13 November 2026 run:** Output reached 3,815 tokens/s at full concurrency with zero preemptions, while per-client decode dropped from 63 to 9.9 tokens/s and TPOT p50 rose from 15.5 ms to 99.0 ms. Single-client decode stayed at 58 to 66 tokens/s across prompt lengths; prefill grew from 0.4 s at 4K tokens to 625 s at full context. Evidence: [20261113-c550-deepseek-v4-flash-0731-comprehensive](../../results/20261113-c550-deepseek-v4-flash-0731-comprehensive/README.md).

Every request in that run hit the 512-token output cap, so short-prompt numbers measure reasoning decode.
TPOT across these benchmarks is estimated from usage and first and last text events rather than true single-token latency.
No DeepSeek run is marked `current` in [results/index.json](../../results/index.json).

## Deployment history

| Date | Hardware | Runtime | Result and status | Evidence |
| --- | --- | --- | --- | --- |
| 2026-11-27 | 8x C550 | SGLang `0.5.19+512ddff883.maca3.10.1.13`, MACA `3.10.1.11` | Experimental. `deepseek-v4-flash-0731-w8a8-sglang` hit 77 tokens/s single-client and 3,500 tokens/s peak with 1,069 SWA pool retractions. `deepseek-v4-flash-0731-w8a8-sglang-dspark` with `GPU_MEM_UTIL=0.85` and `--speculative-algorithm DSPARK` reached 152 tokens/s single-client, TPOT p50 5.9 ms vs 12.5 ms, and 3,194 tokens/s peak with zero retractions. | [baseline](../../results/20261127-c550-deepseek-v4-flash-0731-sglang/README.md), [DSpark](../../results/20261127-c550-deepseek-v4-flash-0731-sglang-dspark/README.md), [overlay](../../results/20261127-c550-deepseek-v4-flash-0731-sglang-spec-vs-nospec/README.md) |
| 2026-11-15 | 4x PPU-ZW810 96 GiB | SGLang `0.5.17`, TP4, FP8 KV | W8A8, 224-request running cap. Peaked at 3,687 tokens/s, 3,685 warmed; 41/41 retrieval passed. | [20261115-ppu-zw810-deepseek-v4-flash-0731-vllm](../../results/20261115-ppu-zw810-deepseek-v4-flash-0731-vllm/README.md) |
| 2026-11-15 | 4x C550 | Stock MetaX vLLM `0.28` | `deepseek-v4-flash-0731-w4a8`. Peaked at 3,160 tokens/s, 58.9 tokens/s single-client; dedicated single-client retrieval failed 0/4 and testing stopped. | [20261115-c550-deepseek-v4-flash-0731-w4a8](../../results/20261115-c550-deepseek-v4-flash-0731-w4a8/README.md) |
| 2026-10-29 | 8x C550 | MetaX vLLM | Obsolete preview `FlexSMQ-AWQ-W8A8`. Measured 56 tokens/s single-client and 674.6 tokens/s at 32 clients; startup reported 1,766,776 KV tokens, or 1.68 full-context requests. | [20261027-c550-deepseek-v4-flash-comprehensive](../../results/20261027-c550-deepseek-v4-flash-comprehensive/README.md), [serving report](../reports/20261027-deepseek-v4-flash-comprehensive-serving.md) |

Never compare numbers across hardware or KV cache formats; use the matched C550 control matrix in [the runtime tarball audit](../reports/20261127-c550-runtime-tarball-audit.md).
Do not start servers from [the deployment history](../history/deepseek-v4-flash.md): its `serve_*.sh` scripts point to removed paths.

## Known problems

* **Concurrent long prompts return wrong answers.**
Four copies of one 32K prompt sent together yielded wrong answers on all 6 finished replies; the same prompt alone answered right.
Concurrent long prefills also stall decode on sibling requests. Cause is an open question: send long prompts one at a time, or start with `MAX_NUM_SEQS=1`.
* **Near-full-context prompts can return empty.**
One prompt around 1M tokens gave an empty answer while synthetic tests up to 262K passed. Raising the context limit does not fix it.
* **Unaligned sequence limits decode about 7x slower.**
`MAX_NUM_SEQS` must be 1, 2, 4, or a multiple of 8; other values miss CUDA graph sizes.
* **DSpark CUDA graph capture fails at batch size 256 on C550.**
`init_forward_metadata_dspark_draft_block` requires 5 KB of thread private memory against MACA's 4 KB limit, failing with `Triton Error [MACA]: memory size or pointer value too large to fit in 32 bit`.
Cap `--cuda-graph-max-bs` and the sequence limit at 128; excess clients queue, pushing TTFT to 20 s.
* **DSpark cannot run on vLLM.**
`vllm_metax/platform.py:1035` forces `VLLM_USE_V2_MODEL_RUNNER=False`, falling back to V1 `EagleProposer` which expects P-EAGLE's `mask_hidden`. No V1 fix exists.
`vllm-metax 0.30.0` at `fa7ea7` removes that force but lacks PR #344, loading `mtp.*` into INT8 modules with uninitialized scales at 0 to 0.6 % acceptance, and lacks Issue #350, where full draft CUDA graphs drop acceptance from 52.5 % to 0.43 %.
* **MXFP4 and DeepSeek-V4.1-Flash fail on C550.**
The native mixed FP4/FP8 backend does not start.
Stock `DeepSeek-V4.1-Flash` is broken on `xcore1002`: `flash_mla` gates FP8 KV to `xcore1600`, INT8 decode is stubbed, BF16 is rejected, and a non-contiguous KV pool stride silently zeroes gathers per Issue #357, alongside Issues #351 and #353 in the runtime audit.
