# DeepSeek 0731 W8A8 deployment preflight

Initial preflight found a PPU target and requested adaptation authorization. The user authorized adaptation. Current deployment evidence is in [the PPU deployment report](../../../../results/20261115-ppu-zw810-deepseek-v4-flash-0731-vllm/README.md).

## Target observed

SSH endpoint: root@<ssh-host>, port 31949. Inspection time: 15 November 2026, approximately 05:33 to 05:37 UTC+08:00. Host: i4p--055fc35c46f8-yeyatuyxaj.

| Item | Observation |
| --- | --- |
| Devices | Four PPU-ZW810, 98,304 MiB each, idle, 2 MiB allocated per device |
| Driver | PPU-SMI 1.31; driver 1.5.3-5239a4; HGGC 13.3 |
| OS | Ubuntu 24.04.2 LTS |
| CPU | 192 available logical CPUs |
| Host RAM | 2.0 TiB; about 1.6 TiB available |
| Container memory limit | 750,545,534,976 bytes (699 GiB) |
| Python packages | torch 2.11.0, SGLang 0.5.17, compressed-tensors 0.19.0, transformers 5.12.1 |
| Prior MetaX deployment | /root/deepseek-w8a8 and /opt/conda absent; mx-smi absent |
| Checkpoint | Existing tenant checkpoint directory accessible; config identifies DeepseekV4ForCausalLM and expert_dtype int8 |

## Compatibility finding

The existing tuned controller/profile targets eight MetaX C550 devices with vLLM-MetaX 0.28. This target uses four PPU devices and SGLang. Installing the MetaX runtime would not provide a compatible device backend.

Installed SGLang has DeepSeek V4 code and PPU-specific INT8 support through its separate w8a8_int8 path. However, the requested MetaX checkpoint uses the compressed-tensors profile. The installed compressed-tensors MoE selector explicitly rejects dynamic-token INT8 W8A8 outside NPU:

`/usr/local/lib/python3.12/site-packages/sglang/srt/layers/quantization/compressed_tensors/compressed_tensors.py`, around lines 814-822:

> The W8A8Int8 Fused MoE scheme is implemented only for NPU for now.

Relevant installed code inspected: deepseek_v4.py, w8a8_int8.py, compressed_tensors.py and deepseek_v4_hook.py. Selecting another quantization loader or modifying the runtime requires a compatibility investigation and potentially an unsupported workaround. No such workaround was attempted.

## Benchmark scope prepared

Reuse lib/bench_matrix.py, serving_sweep.py, prepare_context_cases.py and plot_bench.py. Prior reference is ../20261113-0731-comprehensive/README.md: concurrency 1,2,4,8,16,32,64,128,256,384; context targets 4K,16K,64K,131K,262K and approximately 1M; context concurrency 1,2,4 within a total prompt budget. Preserve streaming request records, telemetry, Prometheus evidence, manifests, arguments and tool hashes. Add retrieval checks with enough output budget to finish, since the earlier 256-token performance cases largely stopped during reasoning.

No throughput or latency result exists for this host.

## Required decision

Either provide a MetaX C550 server matching the existing deployment, or authorize a PPU compatibility investigation for this exact W8A8 checkpoint. Workspace AGENTS.md requires stopping and asking before unsupported-runtime workarounds.

No credentials were saved. No packages, runtime files, checkpoints, caches or services were changed remotely. No checkpoint integrity checks were performed. No commits were made.

## Follow-up source inspection

Read-only inspection confirmed the checkpoint stores its quantization metadata under `compression_config`, with `quant_method=compressed-tensors`, INT8 static per-channel symmetric weights, and INT8 dynamic per-token symmetric activations. The separate installed `W8A8Int8Config` documents those same numerical schemes and maps ignore lists through the model weight-name mapper. DeepSeek V4 has PPU-specific INT8 weight-loader handling. No runtime override, config edit or model loading was performed.

## Authorization and loader correction

The user authorized PPU adaptation. Subsequent inspection of installed SGLang `model_config.py` found an explicit compatibility map allowing CLI `w8a8_int8` with checkpoint `compressed-tensors` metadata. This supersedes the earlier conclusion that a loader override necessarily requires source changes. The default compressed-tensors selector still rejects PPU INT8 MoE; the supported CLI override is the first trial. RAM staging and initial TP4 eager smoke launch are in progress.

