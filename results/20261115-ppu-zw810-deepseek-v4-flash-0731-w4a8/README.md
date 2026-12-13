# DeepSeek V4 Flash 0731 W4A8 on PPU: preflight

15 November 2026. Target: four PPU-ZW810 devices at SSH port 31949.

The authorized `metax-tech/DeepSeek-V4-Flash-0731-W4A8` checkpoint is present in the user's tenant folder. Its `config.json` specifies compressed-tensors INT4 MoE weights and dynamic INT8 activations. The installed SGLang 0.5.17 source at `sglang/srt/layers/quantization/compressed_tensors/compressed_tensors.py`, lines 830–837, explicitly raises `NotImplementedError` for the dynamic token W4A8 INT8 fused MoE scheme outside NPU. This is a source-level compatibility finding, not a failed launch or proof that no other runtime exists. SGLang's [PPU roadmap](https://github.com/sgl-project/sglang/issues/37519) identifies a DeepSeek V4 W8A8 PPU test; it does not establish support for this INT4 checkpoint.

No W4A8 stage, launch or benchmark was attempted. The existing W8A8 service and RAM keeper were alive and health returned HTTP 200 during preflight. A runtime change or unsupported workaround requires user direction under workspace rules. The separate [C550 W4A8 report](../20261115-c550-deepseek-v4-flash-0731-w4a8/README.md) records a 3,160 tok/s performance peak and unresolved retrieval failures; those results are not PPU measurements.

## Follow-up: installed PPU W4A8 path

The installed runtime also contains a separate `mixed_precision_w4` implementation for PPU, using ACEXT for INT4 experts and INT8 activations. This corrects any impression that PPU W4A8 kernels are wholly absent. SGLang's [SAIL roadmap](https://github.com/sgl-project/sglang/issues/37519) describes that path, and T-Head's [DeepGEMM fork](https://github.com/t-head/DeepGEMM-for-sail) also lists A8W4 INT8 kernels for ZW810. Neither source establishes that this MetaX compressed-tensors export can be loaded by that SGLang implementation.

The checkpoint declares `quant_method: compressed-tensors`. Installed `model_config.py` reads `compression_config` and rejects an explicitly selected quantization method that does not match its declared method unless listed compatible; `mixed_precision_w4` is not listed as compatible with compressed-tensors. Its own `from_config` also identifies serialized weights by the `mixed_precision_w4` string. Thus simply choosing the PPU path is not established as supported for this checkpoint. Adapter or metadata changes would require checking packed-weight layout and correctness, and fall under the workspace stop-and-ask rule for unsupported-runtime workarounds. No such change or test was made.
