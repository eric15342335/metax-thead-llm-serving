# PPU GLM investigation — 26 October 2026

## Source selection

The image's SHA-bound model verification receipt identifies ModelScope repository `T-HEAD/GLM-5.3-Flash-Quant-W-INT8-PerChannel-A-INT8-PerToken`, revision `9f7ff65febc8bb3f423972561030366e0a6e8dfa`, 72 files totaling 328,697,665,988 bytes. The source runtime receipt identifies `t-head/sglang-for-sail`, commit `e62cdd0084212b7cb535b7de645fc985df9c3dca`. Historical acceptance receipts describe the captured image, not this new single-card instance.

The exact model card was fetched from ModelScope's API directly on the instance and its published SHA256 verified. It specifies static per-channel INT8 weights and dynamic per-token INT8 activations, SGLang `w8a8_int8`, and TP8. Its sample enables speculation; the captured image's tested profile explicitly disables it, so the captured runtime profile takes precedence.

Primary references:

- [T-Head checkpoint](https://www.modelscope.cn/models/T-HEAD/GLM-5.3-Flash-Quant-W-INT8-PerChannel-A-INT8-PerToken)
- [T-Head vendor runtime](https://github.com/t-head/sglang-for-sail)
- [T-Head upstreaming roadmap](https://github.com/sgl-project/sglang/issues/37519): SAIL exposes the CUDA device API; vendor ACEXT and DeepGEMM implement INT8 operations; upstream integration remains in progress.
- [SGLang server arguments](https://docs.sglang.io/docs/advanced_features/server_arguments): dummy loading initializes random weights for profiling. It does not read or validate the real weights.
- [vLLM GLM recipe](https://github.com/vllm-project/recipes/blob/main/models/zai-org/GLM-5.3-Flash.yaml): NVIDIA/AMD/Ascend guidance does not establish PPU compatibility.
- [Ascend GLM guide](https://docs.vllm.ai/projects/ascend/zh-cn/main/tutorials/models/GLM5.3-Flash.html): platform-specific W8A8 variants differ.
- [Sunrise FlagOS checkpoint](https://huggingface.co/FlagRelease/GLM-5.3-Flash-INT8-sunrise-FlagOS): different chip/runtime and conversion path, not selected.

## Network

Prior MetaX instance routing must not be assumed to survive this rebuild. Current instance: proxy variables absent in the interactive shell; TCP loopback10808 accepts connections; 10809 refuses. Direct ModelScope API succeeds, as does a real 1 MiB HTTP 206 checkpoint range redirected to `cdn-lfs-cn-1.modelscope.cn`. The download explicitly disables environment proxies and uses this observed direct path. Four streams initially aggregate approximately 2.6 MiB/s; extrapolation is around 33 hours.

## Evidence boundaries

- One PPU-ZW810, 96 GiB; driver 1.5.3; base torch 2.11.0.
- Device discovery and 32x32 GPU matrix multiplication pass.
- Saved entrypoint `--prepare-only` passes pinned artifact checks.
- Saved execution path asserts 8 visible PPUs and launches TP8. It remains unchanged.
- User authorized a separate TP1/context 4096 dummy allocation harness using the saved environment. Cache and temporary paths are redirected under `/root/glm-ppu-validation`.
- Successful imports or an allocation OOM cannot prove all attention/MHC kernels, real checkpoint loading, multi-card collectives, or 1M context behavior.

## Download

Remote root `/root/glm-ppu-validation`; four-worker process PID6885. Each file uses its pinned manifest revision and SHA256, supports range append, and preserves partial files. Maximum three attempts for ordinary transfer failures. No deletion or automatic cleanup. Full checkpoint completion remains pending.
