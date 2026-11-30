## Batch-1 latency

**No public result I found beats your tuned 62.6–63.2 tok/s at 15.5 ms TPOT on this model and stack.** Searches across Zhihu, Bilibili, CSDN, Juejin, 51CTO, cnblogs, ModelScope, and MetaX’s forum found no reproducible C550 DeepSeek-V4 W8A8 single-stream benchmark. That’s a search result, not proof none exists.

Your MTP failure matches a known upstream issue: [vLLM #52111](https://github.com/vllm-project/vllm/issues/52111) (opened Aug 13, 2026; accessed Nov 13, 2026) reports the same `DeepSeekV4MTPModel` load error and missing `mtp_block.main_norm.weight`. Related [PR #52165](https://github.com/vllm-project/vllm/pull/52165) (opened Aug 13, updated Aug 17; still open when accessed Nov 13) says Flash-0731’s `mtp.*` weights are DSpark draft weights, not standard MTP heads. Its proposed handling is to reject `method=mtp` and direct users to DSpark; it does not add a `main_norm` remapping knob. Current upstream [MTP loader code](https://github.com/vllm-project/vllm/blob/main/vllm/models/deepseek_v4/nvidia/mtp.py) (date unknown; accessed Nov 13) maps standard MTP weights, not `main_norm`.

MetaX v0.28.0 was released Oct 15, 2026. Its [release notes](https://github.com/MetaX-MACA/vLLM-metax/releases) mention DSpark fixes, but I found no fix for this loader error, V2-runner registration, or declaration that V2 is usable on MACA. So DSpark remains a possible latency path only if MetaX supplies a supported MACA V2 integration; your measured TileLang failure means it is not a usable recommendation today.

A Chinese community [DeepSeek-V4-Flash report](https://jishuzhan.net/article/2092475653845864450) (Aug 26, 2026; accessed Nov 13) self-reports 111–128 → 221–235 tok/s single-stream with DSpark=3, and 207 → 829 aggregate tok/s at 20 concurrent requests. It uses A800s, TP4/EP4, BF16 compute, FP8 KV, max context 512K; weight precision and exact single-stream workload are unclear. **Not apples-to-apples** with your 8×C550 W8A8 run, and not a prediction.

## Host RAM and KV

The [vLLM KV-offloading guide](https://github.com/vllm-project/vllm/blob/main/docs/features/kv_offloading_usage.md) (undated; accessed Nov 13) lists CUDA, ROCm, and XPU support, not MACA. I found no public MetaX support statement or extra flag that makes this connector work on MACA. Your OOM and broadcast hang are local measured failures.

The broadcast message has upstream analogues: [vLLM #46933](https://github.com/vllm-project/vllm/issues/46933) (opened Jun 28, closed Jun 29, 2026; accessed Nov 13) linked it to async host pinning during CUDA graph capture; [#46611](https://github.com/vllm-project/vllm/issues/46611) (opened Jun 24; accessed Nov 13) reports similar hangs. These are different hardware and do not establish the cause on your host. Host KV offload looks like a capacity/prefix-reuse tier, not a low-penalty active-decode speedup.

## Batch 64+

MetaX release notes for v0.26 (Sep 16, 2026) list DeepEP support on MACA, including W8A8 paths; [release page](https://github.com/MetaX-MACA/vLLM-metax/releases). That makes EP a candidate for an A/B comparison against your TP path, but I found no matching C550/V4 benchmark. In the A800 report above, EP benefit appeared at higher concurrency, not at 16 or fewer requests—useful direction, not transferable proof.

A separate [C500 64G report](https://www.kufuwu.com/report/1947.html) (Oct 26, 2026; accessed Nov 13) gives 63.3 aggregate tok/s at batch 1 and 1,851.8 tok/s at batch 64 for **Qwen3.5-9B BF16** on one C500 with vLLM 0.21.0. The similar single-user rate is not comparable to your much larger model; its batch-64 figure is not comparable to your 8-GPU V4 workload either.

**Practical next move:** keep the tuned profile for batch 1; pursue a supported MetaX DSpark/V2 path for latency, and test EP only for the batch-64+ target.