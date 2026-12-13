# Qwen3.8-Flash-Next W8A8 on 4 × MetaX C550 (Experimental FlagOS Image, 11 December 2026)

Short-prompt concurrency benchmark (`--short-max-output 256`, `--short-waves 2`, `--short-min-requests 8`) of `Qwen3.8-Flash-Next` (`jxy/Qwen3.8-Flash-Next-MoE-Quant-W-INT8-PerChannel-A-INT8-PerToken`, 221 GiB RAM-staged) on 4 × MetaX C550 (64 GiB HBM2e each, MACA `3.9.0.31`, KMD `3.8.30`, `vLLM 0.32.0` + `vllm-plugin-fl 0.3.0rc2.post1`).

- Launch script: [../../server/serve-c550.sh](../../serve/c550/qwen3.8-flash-next/serve-c550.sh) (`--max-model-len 65536`, `--engram-config '{"cpu_offload": true}'`, `FULL_AND_PIECEWISE` CUDA graphs)
- Runtime patch: [../../server/vllm-qwen4-exp-unfuse-quant-indexer.diff](../../serve/c550/qwen3.8-flash-next/vllm-qwen4-exp-unfuse-quant-indexer.diff) (unfuses `indexer.index_qk_proj` from `qkv_proj` for mixed-quant checkpoints and dispatches `apply_qsa_rope` through `CustomOp`)
- Runs compared: `Spec Off` (`C1`–`C64` in [../20261211-c550-spec-off/](../20261211-c550-qwen3.8-flash-next-vllm-spec-off/)) vs `Spec On (MTP=3)` (`C1`–`C16` in this folder)

## Summary

See [tables.md](tables.md), [concurrency.png](concurrency.png), and [concurrency.svg](concurrency.svg).

- `Spec Off` scaled from `29 tok/s` (`TPOT p50 = 33.1 ms`) at `C1` to `179 tok/s` at `C16` and `420 tok/s` at `C64`, with `0` preemptions/retractions.
- `Spec On (MTP=3)` was ~20–39% slower across `C1`–`C16` (`19 tok/s` at `C1` to `113 tok/s` at `C16`).
- Raw records (`.jsonl`, `.prom`, `telemetry.log`, server/bench logs) are git-ignored on disk beside this report.
