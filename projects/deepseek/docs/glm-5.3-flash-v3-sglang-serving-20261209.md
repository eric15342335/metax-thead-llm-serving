# GLM-5.3-Flash v3 W8A8 INT8 Serving on 8x MetaX C550 (9 December 2026)

Production serving summary for `glm-5.3-flash-w8a8-int8-v3` under `SGLang 0.5.21` on 8x MetaX C550 GPUs (`TP=8`, `DCP=1`), configured with [glm-5.3-flash-w8a8-int8-v3-sglang.env](../../../serve/c550/models/glm-5.3-flash-w8a8-int8-v3-sglang.env) and [glm-5.3-flash-adaptive-spec.json](../../../serve/c550/models/glm-5.3-flash-adaptive-spec.json).

| Area | Configuration and flags | Measured capacity and results |
| --- | --- | --- |
| API | Endpoint `llm.eric310.tech`, model ID `glm-5.3-flash` (mapped via new-api) | W8A8 INT8 quant of `GLM-5.3-Flash-Derisked-BF16`, `307 GB` RAM-staged weights |
| Hardware | 8x MetaX C550, 8x8 MetaXLink full mesh, `2.0 TiB` host RAM | `512 GiB` HBM2e total (`64 GiB` per GPU) |
| Runtime | `SGLang 0.5.21`, MACA `3.10.1.11`, `torch 2.10.0+metax3.10.1.3`, `mcoplib 0.4.13` | `TP=8`, `DCP=1`, overlap scheduling enabled, `165s` cold boot |
| Context and concurrency | `CONTEXT_LEN=262144` (`256K`), `MAX_MAMBA=80`, `--mamba-max-states-per-path 2`, `--cuda-graph-bs-decode 1 2 4 8 16` | `16` concurrent GPU decodes (supports `20` to `30` parallel Claude Code subagents with tool-wait time) |
| HBM KV and VRAM | `--kv-cache-dtype int8`, `GPU_MEM_UTIL=0.86` | `1.53M` HBM KV slots (about 12 simultaneous 128K sessions); `61.73 GiB` peak and `2.27 GiB` free at `249K` prefill |
| HiCache L2 (pinned RAM) | `--enable-hierarchical-cache`, `--hicache-size 60`, `write_through`, `page_first_direct`, `direct` IO | `8.41M` KV slots (`53.3 GB` KV and `6.7 GB` Mamba per rank); XTT pinned RAM at `47.3%` (`716` / `1512 GiB`) |
| HiCache L3 (`tmpfs` RAM) | `--hicache-storage-backend file`, `/dev/shm/hicache-l3`, `SGLANG_HICACHE_FILE_BACKEND_MAX_SIZE=450G`, `eviction_ratio=0.9`, `--hicache-storage-prefetch-policy wait_complete` | About `30.8M` KV slots (deduplicated on TP rank 0 at `~8.1 KB` per token); about `278 GiB` host RAM free even at full L3 |
| Total cache pool | HBM + L2 + L3 (RAM-only; L3 survives server restarts via `/dev/shm`) | About `40.7M` KV slots (roughly 310 full 128K sessions) |
| Adaptive speculative decoding | `--speculative-algorithm NEXTN`, `--speculative-adaptive`, `--speculative-eagle-topk 1`, `ema_alpha=0.2`, `warmup_batches=10`, `update_interval=5` | Lossless EMA tiers: `[1, 2, 3]` steps at batch sizes 1 to 7, `[1, 2]` at batch sizes 8+; full CUDA graph capture on every tier |
| MetaX fusion flags | `MX_ENABLE_KDA_PROJECTION_FUSION=1`, `MX_ENABLE_GLM5_NEXT_TILELANG_MHC_RMSNORM=1`, `MX_ENABLE_FUSE_SILUMUL_QUANT=1`, `MX_USE_MCOPLIB_KDA=1` | Active on prefill and decode; `libssl-dev` installed for `hicache_hash_cpp` |
| Decode throughput | Warm greedy `300` tokens (BS=1) and `200` tokens x 16 (C=16) | BS=1: `90.3` to `93.9 tok/s`; C=16: `627.7` to `659.7 tok/s` aggregate |
| Prefill and cache TTFT | `135K` prompt (`135K` cached) | Cold `22.02s` (`6.16K tok/s`), HBM hit `0.88s`, L2 RAM hit `1.21s`, L3 `tmpfs` hit `9.42s` |
