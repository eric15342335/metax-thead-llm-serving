# DeepSeek-V4-Flash deployment investigation

## Outcome

The selected official mixed FP4/FP8 model has a native loader implementation in the installed MetaX vLLM package. The missing piece on the C550 is an MXFP4 MoE execution backend. The real selector probe rejects the deployment configuration, so the 159.6 GB checkpoint was not downloaded.

The remaining possible path is the optional upstream MXFP4 emulation backend. It requires amd-quark; the package is not installed. A process-local diagnostic suggests that the TritonExperts support check passes on MACA when that single dependency gate is bypassed, so a bounded isolated dependency/kernel check is the next useful action. No installation or model download has started.

## Target and metadata

Repository: deepseek-ai/DeepSeek-V4-Flash  
Model architecture: DeepseekV4ForCausalLM  
Model type: deepseek_v4  
Expert format: FP4  
Other quantized tensors: FP8, e4m3, block size [128, 128]  
Prior pinned HF snapshot: 60d8d70770c6776ff598c94bb586a859a38244f1  
ModelScope master API: 58 files, 46 safetensors shards, 159,628,909,835 bytes total  
Index SHA256: 7e975ba3bef8947a94e7da0abd60888375b232b4dfad883d596653e65c6ba522a  
First shard metadata SHA256: 5176586613905d4beaadbaea1cfecd1693e17f9dda4a0ea09d99aab7d3f2f5b7c; size 1,059,061,856 bytes.

## Installed package and hardware

Host: Fudan instance, 8 MetaX C550 GPUs  
Each device: 63.59 GiB visible; device capability 8.0  
MACA: 3.8.2.6  
Torch: 2.10.0+metax3.8.2.2  
vLLM: 0.28.0  
vLLM-MetaX: 0.28.0+g666b8f.d20260929.maca3.8.2.401.torch2.10.0  
MCOP: 0.4.13, build commit cdc10b7  
Transformers: 5.17.0  
SGLang: not installed  
VLLM_METAX_SUPPORTS_FP8: unset; plugin reports false by default.

No package, base environment, driver, or vendor stack was changed.

## Loader path

Installed `vllm_metax/models/deepseek_v4/metax/model.py` has model-specific DeepSeek-V4 checkpoint mapping:
- FP4 experts route to Mxfp4MoEMethod.
- FP8 non-expert/shared linear layers route through Fp8LinearMethod.
- FP4 expert scales and FP8 linear scales use separate scale-name mappings.
- E8M0 scale byte handling is preserved by the model loader; it does not convert this checkpoint into W8A8.

Installed `vllm_metax/registry/quant_config/fp8.py` confirms `store_dtype == mxfp4` selects `Mxfp4MoEMethod`, while FP8 serialized routed experts select `Fp8MoEMethod`, and FP8 linear layers select `Fp8LinearMethod`.

## C550 selector probes

The reproducible probe script is preflight_mxfp4.py. It constructs a synthetic DeepseekV4 FusedMoEConfig, on `cuda:0`, then invokes the installed model's MXFP4 backend selector. This does not read weights.

Config: 256 experts, top-4, hidden 4096, intermediate 2048, BF16 input, DeepseekV4 routing.

Automatic selector result:
- `NotImplementedError: No MXFP4 MoE backend supports the deployment configuration.`

Explicit backend results:
- Marlin: kernel does not support current device maca.
- Triton-unfused: kernel does not support current device maca.
- Humming: kernel does not support current device maca.
- Emulation: kernel requires amd-quark package.

The upstream automatic priority list on non-ROCm tries FlashInfer TRTLLM, DeepGEMM, Marlin, and Batched Marlin. The installed C550 capability is 8.0. The MetaX DeepGEMM MegaMoE path checks for capability major 10 (SM100) and rejects this card.

The GPU query and selector use the installed vendor plugin, with the startup log showing `Platform plugin metax is activated`. MCOP validates runtime Torch 2.10.0+metax3.8.2.2 and MACA 3.8.2.6.

## Emulation gate

Installed `vllm/model_executor/layers/fused_moe/experts/ocp_mx_emulation_moe.py` explicitly describes OCP MX emulation as on-the-fly FP4 dequantization to BF16 followed by TritonExperts. Its `is_supported_config` first requires `has_quark()`.

Actual installed state: `has_quark()` is false; Python cannot find `quark`.

A diagnostic temporarily patched only the imported `has_quark` predicate within one Python process. The emulation class then returned `(True, None)` from `is_supported_config` on device maca for a minimal synthetic config (8 experts, top-2, hidden/intermediate 128). This did not change any installed source, package, or environment variable. It establishes the next viable bounded experiment. The next step is inspecting amd-quark wheel metadata and then testing an isolated `/root` overlay only if its dependencies are compatible with MACA. After that, run a tiny synthetic dequant + expert kernel before any model shard transfer.

## Vendor SGLang route

The instance has no installed `sglang` package. The pinned MetaX SGLang handbook at commit 21b326b3d748412389789953bb65a28ee42779b3:
- section 3.3.2 gives DeepSeek-V4-Flash-W8A8 for MXC5XX/MXC600, TP8;
- section 3.3.5 gives DeepSeek-V4-Flash-FP8 for MXC600U;
- does not provide a C550 recipe for the official mixed FP4/FP8 checkpoint.

The published SGLang hardware cookbook is also checked; its verified current DeepSeek-V4 recipes cover NVIDIA/AMD hardware rather than MetaX C550. No official vendor native mixed C550 path was found.

## Network and disk

A prior direct ModelScope CDN 1 MiB range request returned HTTP 206 in 1.27 s (0.785 MiB/s). A serial 159.6 GB transfer at that measured rate would take about 56.5 hours. The separate routing task has a selective localhost proxy at `127.0.0.1:10809`, with ModelScope API and package host checks successful; it did not measure a large model transfer. Disk was reported as 3.2 TB free under `/root` with inodes 1% used.

## Remote activity

No model weights downloaded. No installation performed. No model server is running. No remote personal artifacts have been written yet. An idle SSH PTY is available to continue the next bounded test. All future remote personal files must remain under `/root/
