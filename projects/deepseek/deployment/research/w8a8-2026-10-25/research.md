# W8A8 deployment research — 25 October 2026

## Result and correction
The prior preflight imported `select_int8_moe_backend` from `vllm.model_executor.layers.fused_moe.oracle.int8`. MetaX's compressed-tensors MoE implementation imports a separate function from `vllm_metax.model_executor.layers.fused_moe.oracle.int8`. Therefore the upstream-only rejection cannot establish that the vendor loading path fails. No corrected remote test has been executed.

[MetaX compressed-tensors W8A8 MoE source](https://github.com/MetaX-MACA/vLLM-metax/blob/releases/v0.28.0/vllm_metax/registry/quant_config/compressed_tensors_moe/compressed_tensors_moe_w8a8_int8.py)

The correct vendor selector resolves vendor Triton/Batched Triton and batched DeepGEMM experts. A future bounded preflight should use that function, vendor config construction, the real checkpoint settings, and normal plugin initialization. It must verify actual kernel execution and numerical accuracy against a reference, rather than only support predicates. Do not bypass predicates. For TP8, derive per-rank dimensions through the runtime rather than manually copying TP1 dimensions.

[MetaX INT8 selector](https://github.com/MetaX-MACA/vLLM-metax/blob/releases/v0.28.0/vllm_metax/model_executor/layers/fused_moe/oracle/int8.py)

## Concrete vendor checkpoint
`metax-tech/DeepSeek-V4-Flash-FlexSMQ-AWQ-W8A8`

Config and file list fetched from ModelScope API, metadata only. Local snapshots: config.json, files.json, model-card.md, llmc_qconfig.yaml in this directory. Model card is a generic placeholder, not a detailed deployment guide.

- 30 safetensors shards, 297,368,500,848 weight bytes (297.37 GB / 276.94 GiB).
- All listed files: 297,384,457,950 bytes; 40 entries including a zero-byte editor swap entry. No model weights fetched.
- DeepseekV4ForCausalLM; hidden 4096; expert intermediate 2048; routed experts 256; six experts/token; o_groups 8; 43 hidden layers; one nextn/MTP layer.
- `compression_config.quant_method=compressed-tensors`, `format=int-quantized`.
- INT8 symmetric static per-channel weights; INT8 symmetric dynamic per-token input activations; explicit ignored BF16 modules.
- Quant recipe calls itself FlexSmoothQuant with flex_type awq. AWQ in the model name does not mean this is a conventional INT4 AWQ checkpoint.
- This is the preview/MTP vendor artifact; do not describe it as a verified 0731/DSpark quantization.

[Vendor model repository](https://www.modelscope.cn/models/metax-tech/DeepSeek-V4-Flash-FlexSMQ-AWQ-W8A8)
[Config API](https://www.modelscope.cn/api/v1/models/metax-tech/DeepSeek-V4-Flash-FlexSMQ-AWQ-W8A8/repo?Revision=master&FilePath=config.json)

MetaX support explicitly recommends that repository for eight C500 cards and provides a vLLM TP8/BF16-KV command. Its older image instructions require obtaining a model-specific image through support.

[MetaX support deployment answer](https://developer.metax-tech.com/forum/t/deepseek-v4-flash-liang-hua-bu-shu/468/)

## Existing image route
Current release notes map vLLM-MetaX 0.28 to MACA 3.8.2.x, Torch 2.10, MCOP 0.4.13, matching the recorded instance family. This supports keeping the image for the corrected preflight. Plugin guidance specifies BF16 full-attention KV and INT8 indexer storage, so copying upstream NVIDIA FP8 KV flags is inappropriate.

[0.28 release notes](https://vllm-metax.readthedocs.io/en/latest/release/0.28.0/index.html)
[DeepSeek-V4 vendor implementation notes](https://github.com/MetaX-MACA/vLLM-metax/blob/releases/v0.28.0/vllm_metax/models/deepseek_v4/README.md)

After a corrected synthetic test and loader/config inspection pass, an initial inference attempt should use the vendor artifact, TP8, BF16 KV, small context/concurrency, eager mode, and no speculative decoding. This conservative starting point is our proposal, not a vendor-tested command. Do not force SGLang's `w8a8_int8` flag into vLLM; retain the checkpoint's compressed-tensors metadata.

## Vendor SGLang alternative
The release/v0.5.19 manual documents Flash W8A8 on eight MXC5XX/MXC600 cards: TP8, BF16 KV, `--quantization w8a8_int8`, and MTP EAGLE213. It requires a matching vendor environment. Its model-table link is generic, so the exact SGLang checkpoint pairing still needs confirmation. Installing generic PyPI SGLang into the current base is not validated by this recipe.

[Vendor SGLang manual, section 3.3.2](https://github.com/MetaX-MACA/sglang/blob/release/v0.5.19/docs/docs/basic_usage/metax_popular_model_usage.md#332-deepseek-v4-flash-w8a8mxc5xxmxc600tp8mtp213)

## Current state
Research only this turn; no server changes or subagents. Earlier upstream preflight remains evidence of that entrypoint only. Next proposed experiment: corrected MetaX selector plus tiny W8A8 execution. User's stop-on-failure preference remains in force.