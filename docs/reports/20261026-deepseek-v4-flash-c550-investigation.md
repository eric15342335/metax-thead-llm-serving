# C550 reduced-model benchmark — 26 October 2026

Reconstructed from retained summary.json after a documentation-update error. The previous rendered report could not be recovered verbatim. Its original build_report.py and all raw results remain available.

These are reduced random-weight BF16 model experiments on one C550, not full checkpoint inference or model quality measurements. Sustained workload: 154 requests, 19,712 output tokens; responses verified and cached tokens zero.

| Input/output tokens | Concurrency | Requests | TTFT median/p95 ms | Latency median/p95 s | Median decode tok/s | Aggregate output tok/s |
| --- | --- | --- | --- | --- | --- | --- |
| 4/128 | 1 | 30 | 18.23/19.14 | 0.917/0.932 | 141.28 | 139.26 |
| 128/128 | 1 | 30 | 18.32/19.34 | 0.915/0.919 | 141.61 | 139.62 |
| 512/128 | 1 | 30 | 18.91/19.87 | 0.928/0.932 | 139.70 | 138.38 |
| 128/128 | 4 | 64 | 28.63/74.79 | 0.981/1.044 | 133.48 | 517.46 |

Full JSON evidence: ../research/c550-2026-10-26/research-20261026/summary.json. Candidate configs/results, raw telemetry and original report generator are retained beside it.

Date: 26 October 2026 (Asia/Hong_Kong).

The initial test ran a synthetic model through the installed MetaX V4 implementation. It did not run a published DeepSeek checkpoint. Its token IDs have no decoded text in our evidence because tokenizer initialization was deliberately skipped.

Original outputs:

| Input IDs | Output IDs | Client wall time |
|---|---|---|
| [0,10,20,30] | [508,30,508,30] | 75.453586 s, compilation/warm-up included |
| [0,11,21,31] | [2484,31,2484,31] | 0.058618 s |

The warm four-token end-to-end rate was 68.24 output tokens/s. The longer measurement supersedes it for performance analysis.

Exact original architecture:

| Property | Synthetic smoke | Published V4-Flash |
|---|---|---|
| Class/model type | DeepseekV4ForCausalLM / deepseek_v4 | Same class/type |
| Transformer layers | 2 | 43 |
| Hidden width | 4096 | 4096 |
| Routed experts per layer | 8 | 256 |
| Routed experts selected per token | 2 | 6 |
| Shared experts | 1 | 1 |
| Attention | 64 query heads, 1 KV head, head dimension 512 | Same |
| Query low-rank projection | 1024 | 1024 |
| Output groups / low-rank projection | 8 / 1024 | Same |
| Indexer heads / head dimension / top-k | 64 / 128 / 512 | Same |
| Sliding window | 128 | 128 |
| Compression per layer | [0, 4] | 0/4/128 schedule |
| Vocabulary | 4096 | 129280 |
| Context limit | 1024 | 1048576 |
| Weight format | Dummy BF16 | FP8 dense + FP4 routed experts |
| KV format tested | BF16 | Depends on deployment recipe |
| Residual mixing | mHC multiplier 4, Sinkhorn 20 | Same family |
| Hash routing / MTP / DSpark / vision / HCA128 | Not exercised | Present in relevant full configurations |

Dummy floating-point weights use uniform[-0.001, 0.001], per-parameter seed 1234 in this installed loader. Integer tensors are not initialized by that helper: the W8A8 tests establish execution of the quantized path, not correctness of pretrained quantization values.

Installed SGLang branch: sglang-0.5.12_rel3.7.1-glm5; commit 20f29f5d2fbdf6c519abd2582f3d80a10a06ad1b. The checkout's configured origin is a vendor-internal path; do not assert that this exact commit is published in the public fork.

The new candidate tests retain Flash/Pro hidden widths, attention heads and indexer top-k, but shrink layers/experts/vocabulary/context and remove published FP8/FP4 quantization for the BF16 architecture check. Both vendor W8A8 tests retain compression_config and log quant=compressed-tensors. None validates original checkpoint loading or full model capacity. VisionExp only exercises its text path; the installed server reports has_image_understanding=false.

Primary online sources:

- [Official V4-Flash config](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/config.json)
- [Official V4-Flash-0731 card](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731)
- [Official Pro-0813 on ModelScope](https://modelscope.cn/models/deepseek-ai/DeepSeek-V4-Pro-0813)
- [Official V4.1-Flash card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)
- [Official V4.1-Flash-1017 card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)
- [MetaX FlexSMQ W8A8](https://modelscope.cn/models/metax-tech/DeepSeek-V4-Flash-FlexSMQ-AWQ-W8A8)
- [MetaX 0731 W8A8](https://modelscope.cn/models/metax-tech/DeepSeek-V4-Flash-0731-W8A8)
- [FlagOS Flash card and deployment](https://huggingface.co/FlagRelease/DeepSeek-V4-Flash-metax-FlagOS)
- [FlagOS Pro card and deployment](https://huggingface.co/FlagRelease/DeepSeek-V4-Pro-metax-FlagOS)
- [MetaX support staff on V4 deployment and version constraints](https://developer.metax-tech.com/forum/t/mu-xi-c500shang-bu-shu-deepseek-v4/751/)
- [Current upstream SGLang 0.5.22 release](https://github.com/sgl-project/sglang/releases/tag/v0.5.22)
- [MetaX vLLM 0.28.0 release mapping](https://vllm-metax.readthedocs.io/en/stable/release/0.28.0/en.html)

Latest release conclusions:

V4-Flash-0731 is an official release replacing the preview; it includes DSpark. V4.1-Flash-1017 is a minor update to the September V4.1 model. V4.1 uses a distinct DeepseekV41ForCausalLM / deepseek_v41 configuration with nested text/vision configs. Its 40-layer Causal Encoder-Decoder backbone has 20 encoder and 20 decoder layers, 384 routed experts top 6 plus 1 shared, CSA2, cross-layer cache/index reuse, Engram conditional memory and DSpark. The card distinguishes 552B backbone from 196B Engram parameters. It is not a V4 checkpoint swap.

The current upstream 0.5.22 release includes V4.1 work and requires Python>=3.11; an older cookbook statement still says preview-only. Prefer the dated release over that stale general statement. No verified current MetaX V4.1 adaptation was located, and actual startup rejected both V4.1 configs.

The vendor 0.28.0 runtime maps to MACA 3.8.2.x, PyTorch 2.10, mcoplib 0.4.13; this instance has MACA 3.7.1.13, PyTorch 2.8 and mcoplib 0.4.7. A matched vendor image is an upgrade route for investigation; do not replace this environment with generic upstream wheels and assume MetaX kernels remain compatible.

Full-model capacity:

The GPU has 64 GiB VRAM; container host-memory cap 174 GiB. File-manifest measurements (weight files only, no weights downloaded) are saved in package-sizes.json. Checkpoint storage is not exact resident-memory demand, but these sizes establish that none of the published packages fits entirely in one 64 GiB GPU. Original mixed FP4/FP8 Flash is the only listed family whose stored weights could potentially fit within combined GPU+host memory. W8A8, Pro, V4.1 and FlagOS packages exceed even the combined 238 GiB nominal capacity.

FlagOS preflight verified dedicated pre-sharded model*-mp16 / model*-mp64 layouts, no config.json, and absent FlagGems/FlagTree/vLLM runtimes. These two are blocked full-package checks, not inference passes. Their supplied deployment instructions describe multiple GPUs/nodes.

Scope limits: no model weights/tokenizers downloaded; no dependencies installed; no existing runtime sources changed; no full-context, full-expert, full-depth, MTP/DSpark, vision, distributed inference, or language-quality validation. Logs and caches preserved. Planning and this report remain on the personal computer.

