Research update — DeepSeek V4.1 on MetaX, 26 October 2026

**Correction: MetaX V4.1 adaptation already exists. We do not have to wait for adaptation work to begin. Our installed image is older than the development code, and a production-ready C550 image has not been verified.**

**Strongest evidence**

- MetaX's vLLM repository explicitly registers `DeepseekV41ForCausalLM` and V4.1 DSpark classes. Its implementation imports `MacaDeepseekV41FP8Config` and contains MetaX attention, compressor, sparse-MLA, INT8 KV-cache and mHC code. This is more than a model-name alias. [Registration](https://github.com/MetaX-MACA/vLLM-metax/blob/703172700abbd84143e530c7c4a723e06619327a/vllm_metax/models/__init__.py), [V4.1 entry point](https://github.com/MetaX-MACA/vLLM-metax/blob/703172700abbd84143e530c7c4a723e06619327a/vllm_metax/models/deepseek_v41/__init__.py).
- The V4.1 directory exists on `master` and `v0.30.0-dev`; it is absent from the inspected `v0.28.0` stable tag. The repository says `master` tracks upstream and functionality is not guaranteed. [Development branch](https://github.com/MetaX-MACA/vLLM-metax/tree/v0.30.0-dev/vllm_metax/models/deepseek_v41), [branch policy](https://github.com/MetaX-MACA/vLLM-metax#branch).
- MetaX publishes [DeepSeek-V4.1-Flash-W4A8-PerChannel](https://modelscope.cn/models/metax-tech/DeepSeek-V4.1-Flash-W4A8-PerChannel). Its config specifies the V4.1 architecture and compressed-tensors quantization: per-channel INT8 linear weights, dynamic per-token INT8 activations, and INT4 MoE weights. Its model card is a generic template and does not establish which original checkpoint revision it derives from.
- A public October 23 issue reports actual generation on eight C500 GPUs with that checkpoint, vLLM 0.32 and vLLM-MetaX 0.30.0+g1f36d74. It reports a DSpark validity-mask bug and improved acceptance after a proposed fix. The issue remains open with no comments at the time checked. This is user-reported execution evidence, not vendor certification or our own C550 validation. [Issue 350](https://github.com/MetaX-MACA/vLLM-metax/issues/350).

**Required stack differs substantially**

| Component | Our measured instance | Public V4.1 execution report |
|---|---|---|
| GPU | 1 C550 | 8 C500 |
| Driver | 3.8.30 | 3.10.33 |
| MACA SDK | 3.7.1.13 | 3.9.1.6 |
| Python | 3.10.10 | 3.12.15 |
| PyTorch | 2.8.0 MetaX | 2.10.0 MetaX |
| Inference engine | SGLang 0.5.12 MetaX | vLLM 0.32 + MetaX development plugin |

The current master source pins Python>=3.11,<3.13, torch2.10.0+metax3.9.0.8, mcoplib 0.4.14, TileLang 0.1.12+maca and TVM-FFI 0.1.11+maca. These source pins differ from the issue's later runtime snapshot and should not be mixed arbitrarily. [Project requirements](https://github.com/MetaX-MACA/vLLM-metax/blob/703172700abbd84143e530c7c4a723e06619327a/pyproject.toml), [MACA package pins](https://github.com/MetaX-MACA/vLLM-metax/blob/703172700abbd84143e530c7c4a723e06619327a/requirements/maca_private.txt).

MetaX's SGLang `release/v0.5.21` also includes a V4.1 config translator, vision model and V4.1 execution branches in the shared V4 model. Code inside a vendor fork can be inherited upstream code; its presence alone does not prove MACA/C550 kernel validation. The dedicated vLLM MetaX implementation and C500 execution report are stronger evidence. [SGLang config translator](https://github.com/MetaX-MACA/sglang/blob/2b6d2c59fe1e171947764dd34172a01a7aeec6ec/python/sglang/srt/configs/deepseek_v41.py).

**What this means for us**

1. For another reduced random-weight smoke test, an isolated matched development runtime is a plausible route. Its import/kernel execution on this C550 remains untested. Copying the config class into the old image would not supply the missing runtime.
2. For stable deployment, seek a vendor-provided image explicitly validated for V4.1 on C550, with its host-driver requirements and known DSpark issues. Waiting may be appropriate for that tested package, not for all source adaptation.
3. For the full model, memory remains an independent blocker. ModelScope's file manifest lists 46 safetensors files totaling 503,502,190,560 bytes: **503.50 GB / 468.92 GiB**. This exceeds both 64 GiB VRAM and the nominal 238 GiB combined GPU+container RAM, before overhead. Four-bit expert quantization has not made this a one-card model.

No remote runtime changes, installations or model-weight downloads were performed in this research update. Metadata/config/card snapshots and source evidence are saved locally under `.planning/2026-10-26-dsv4-performance/`.
