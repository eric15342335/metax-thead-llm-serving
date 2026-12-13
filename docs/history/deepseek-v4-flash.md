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

## Short request burst — 29 October 2026

Server on SSH 31189: DeepSeek V4 Flash preview W8A8, TP8, max model length 1,048,576, max sequences 16, batch tokens 4096, GPU memory utilization 0.85 and full decode graphs. The RAM keeper PID 14738 held the verified checkpoint; weights loaded from it in 21.92 seconds. Server startup reported 1,766,776 KV tokens and maximum concurrency 1.68 at full model length.

Sent 100 short requests simultaneously using `seq 1 100 | xargs -P 100 -n 1` and `curl --max-time 180`; [request.json](https://github.com/eric15342335/metax-thead-llm-serving/blob/123f5b7096f126271d7955f92fb338673468bf77/projects/deepseek/results/20261029-port31189-burst/request.json) contains the request (11 prompt tokens, maximum 16 output tokens, thinking off). The 100 requests returned HTTP 200 in four seconds; all 100 responses answered `2` and stopped. The one-second [metrics samples](https://github.com/eric15342335/metax-thead-llm-serving/blob/123f5b7096f126271d7955f92fb338673468bf77/projects/deepseek/results/20261029-port31189-burst/metrics.txt) observed up to 83 waiting. This is a short-request queue and smoke test, not an OOM or accuracy test for 100 full-length prompts. The 103 raw files were copied from `/root/deepseek-w8a8/burst-20261029-1543` with `lib/xfer.sh` and verified by size and SHA-256.

Earlier tests on the same model stack found wrong answers for concurrent 32K prompts and an empty answer for a roughly 1M prompt. Those limitations remain unresolved.

## DeepSeek V4 Flash 0731 DSpark attempt

Date: 30 October 2026 (Asia/Hong_Kong). Instance: SSH port <n>, eight MetaX C550 GPUs, MACA 3.8.2.6, vLLM-MetaX 0.28.0 / mcoplib 0.4.13. Model profile max sequences 504, max model length 1,048,576.

### No-spec loopback controls

Used the unchanged `lib/serving_sweep.py` (SHA-256 `349583266d746a8a8b61575f818d0a36530ba76afeaaaf42df5c750ddf96b78b`), low reasoning, 64-token cap. These are quick single-pass samples; all requests stopped naturally.

| Concurrency | Requests | Generated tok/s | p50 latency |
| ---: | ---: | ---: | ---: |
| 1 | 8 | 45.49 | 0.73 s |
| 32 | 32 | 846.11 | 1.25 s |
| 448 | 448 | 2,870.89 | 4.94 s |

Server-side artifacts: `/root/deepseek-w8a8/results-20261030-maxseq504-dspark-ab/`. The 448 sample is 4.6% below the prior 3,008 tok/s loopback run, so comparisons are directional.

### DSpark startup attempt

Tried `--speculative-config {"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic"}` using block size 5 from this checkpoint's `config.json`. No benchmark traffic was sent. Engine startup failed on all workers with:

`AssertionError: DeepseekV4 fp8_ds_mla layout only supports fp8 kv-cache, got bfloat16`

Log: `/root/deepseek-w8a8/logs/vllm-20261030-045820.log`.

The validated profile was restored without speculative decoding. `dsctl.sh test` returned 258/PASS; server is UP at max sequences 504; RAM keeper PID 7993 remains READY.

The workspace's `AGENTS.md` directs stopping for substantive failures or unsupported-runtime workarounds; no cache-dtype workaround was attempted.

### FP8 KV follow-up

At the user's direction, retried with the temporary overrides `--kv-cache-dtype fp8` and the same DSpark configuration. The log confirms FP8 was selected and the DSpark draft weights loaded (`93 params`), but worker initialization failed before API readiness with:

`AttributeError: 'DSparkDeepseekV4ForCausalLM' object has no attribute 'mask_hidden'`

No DSpark benchmark traffic was sent. Log: `/root/deepseek-w8a8/logs/vllm-20261030-050613.log`. This identifies a vLLM/MetaX model-runtime incompatibility beyond the KV dtype; no additional workaround was attempted.

Restored BF16 no-spec serving from the READY RAM copy. Final smoke test returned 258/PASS, server UP at 504 max sequences and 1,048,576 max model length, RAM keeper PID 7993 READY.

## DeepSeek 0731 max-sequences startup search and throughput sweep

Date: 30 October 2026 (Asia/Hong_Kong). Instance: SSH port <n>, model `deepseek-v4-flash-0731-w8a8`, MetaX vLLM 0.28.0, eight C550 GPUs.

### Startup search

The user requested 512 concurrent sequences. `MAX_NUM_SEQS=512` failed during `FULL_DECODE_ONLY` graph capture; the 67-shape capture list reached 512, workers logged MCCL socket resets, and EngineCore aborted without a more specific root exception. A binary search over valid multiples of eight found 504 as the highest startable value: 264, 384, 448, 480, 496 and 504 all reached READY; 512 failed. At 504, the arithmetic smoke test returned 258/PASS. The saved local and server profiles now default to 504.

### Method

Used the existing `lib/serving_sweep.py` unchanged (SHA-256 `349583266d746a8a8b61575f818d0a36530ba76afeaaaf42df5c750ddf96b78b`). Repeated prompt: `What is 17*23-19*7? Answer with the number only.` Low reasoning effort, streaming, 64-token output cap. The harness counts generated completion tokens including reasoning. Every request stopped naturally; none hit the cap.

Concurrency 1–64 ran from the PC through SSH forwarding. The high-load comparisons ran against the server loopback API using the same collector streamed over SSH stdin, after the forwarded connection refused at high load. The 128 and 256 loopback cases each sent 256 requests (two waves at 128); from 16 upward, each other case sent one request per client. Concurrency 1–8 sent eight requests each. These are quick single-pass saturation measurements, not repeated statistical trials.

| Concurrent requests | Requests | Output tokens/s | Request latency p50 (s) | Source |
| ---: | ---: | ---: | ---: | --- |
| 1 | 8 | 36.52 | 0.91 | PC tunnel |
| 2 | 8 | 60.69 | 1.08 | PC tunnel |
| 4 | 8 | 114.29 | 1.14 | PC tunnel |
| 8 | 8 | 193.63 | 1.35 | PC tunnel |
| 16 | 16 | 361.33 | 1.44 | PC tunnel |
| 32 | 32 | 684.78 | 1.53 | PC tunnel |
| 64 | 64 | 1,157.83 | 1.81 | PC tunnel |
| 128 | 256 | 1,896.94 | 2.21 | Server loopback |
| 256 | 256 | 2,640.86 | 3.12 | Server loopback |
| 384 | 384 | 2,922.63 | 4.16 | Server loopback |
| 448 | 448 | **3,008.00** | 4.71 | Server loopback |
| 504 | 504 | 2,560.61 | 6.26 | Server loopback |

Throughput peaked at 448. The 384→448 gain was 2.9%; at 504, throughput fell 14.9%, so the tested curve had flattened and declined at the maximum setting. The high-load results are most comparable to each other because they used the same remote loopback path.

The 504 setting is a scheduling ceiling, not a promise that 504 long contexts fit in KV cache. The latest KV pool holds 1,766,776 tokens total; this sweep used short prompts.

### Evidence

- Local summaries and request records for 1–256: this directory's `c<N>/` folders.
- Successful server-loopback summaries, request records, metrics and MetaX telemetry: `remote-loopback/`.
- Prompt corpora: `prompts-<N>.jsonl`.
- Failed forwarded-load attempts at 384 and 504 are preserved in the top-level `c384/` and `c504/` folders; those attempts do not represent server inference failures.
- Server-side loopback copies remain under `/root/deepseek-w8a8/results-20261030-maxseq504/`.

## DeepSeek V4 Flash 0731 concurrency sweep

Date: 30 October 2026, Asia/Hong_Kong. Server: SSH port <n>, model `deepseek-v4-flash-0731-w8a8`. The live profile allows four simultaneous sequences (`MAX_NUM_SEQS=4`), so larger request concurrency queues at the server. The measured peak is for this configuration, not an unconstrained sequence-count sweep.

Method: short repeated arithmetic prompt, reasoning effort `low`, 64-token output cap, streaming completions, aggregate generated-token throughput (reasoning tokens included). Concurrency 1–8 used 8 requests per case; 16 used 16 requests; 32 used 32 requests. All requests completed naturally; none hit the output cap. The fast sweep uses one short workload per level and is a saturation check, not a long-duration benchmark.

| Concurrent clients | Requests | Output tokens/s | Requests/s | p50 request latency (s) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 8 | 36.35 | 1.10 | 0.90 |
| 2 | 8 | 61.36 | 1.83 | 1.08 |
| 4 | 8 | 106.89 | 3.29 | 1.21 |
| 8 | 8 | 125.56 | 3.83 | 1.64 |
| 16 | 16 | 116.19 | 3.44 | 3.10 |
| 32 | 32 | 122.72 | 3.65 | 5.02 |

Throughput flattened after 8 clients: 32 clients reached 122.72 tokens/s, 2.3% below the 8-client result. Stop here for the current 4-sequence server. Higher client counts would queue; measuring more active sequences would require restarting with a larger `MAX_NUM_SEQS` and revalidating the server.

Command used for each case:

```powershell
.venv-benchmark-checks/Scripts/python.exe lib/serving_sweep.py --dataset <prompts-N.jsonl> --output <case-output> --concurrency <N> --effort low --max-output-tokens 64
```

The 1, 2, 4, and 8 cases are in `run/`; 16 and 32 are in `c16/` and `c32/`. Prompt files are retained next to them. Shared collector: `lib/serving_sweep.py`, SHA-256 `349583266d746a8a8b61575f818d0a36530ba76afeaaaf42df5c750ddf96b78b`.

The local collector could not sample `mx-smi` on the Windows PC; it recorded API `/metrics` snapshots around each case. GPU state was independently confirmed on the server with MetaX `nvtop --snapshot`.

## DeepSeek 0731 W8A8 deployment preflight

Initial preflight found a PPU target and requested adaptation authorization. The user authorized adaptation. Current deployment evidence is in [the PPU deployment report](../../results/20261115-ppu-zw810-deepseek-v4-flash-0731-vllm/README.md).

### Target observed

SSH endpoint: root@<ssh-host>, port <n>. Inspection time: 15 November 2026, approximately 05:33 to 05:37 UTC+08:00. Host: i4p--055fc35c46f8-yeyatuyxaj.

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

### Compatibility finding

The existing tuned controller/profile targets eight MetaX C550 devices with vLLM-MetaX 0.28. This target uses four PPU devices and SGLang. Installing the MetaX runtime would not provide a compatible device backend.

Installed SGLang has DeepSeek V4 code and PPU-specific INT8 support through its separate w8a8_int8 path. However, the requested MetaX checkpoint uses the compressed-tensors profile. The installed compressed-tensors MoE selector explicitly rejects dynamic-token INT8 W8A8 outside NPU:

`/usr/local/lib/python3.12/site-packages/sglang/srt/layers/quantization/compressed_tensors/compressed_tensors.py`, around lines 814-822:

> The W8A8Int8 Fused MoE scheme is implemented only for NPU for now.

Relevant installed code inspected: deepseek_v4.py, w8a8_int8.py, compressed_tensors.py and deepseek_v4_hook.py. Selecting another quantization loader or modifying the runtime requires a compatibility investigation and potentially an unsupported workaround. No such workaround was attempted.

### Benchmark scope prepared

Reuse lib/bench_matrix.py, serving_sweep.py, prepare_context_cases.py and plot_bench.py. Prior reference is ../20261113-0731-comprehensive/README.md: concurrency 1,2,4,8,16,32,64,128,256,384; context targets 4K,16K,64K,131K,262K and approximately 1M; context concurrency 1,2,4 within a total prompt budget. Preserve streaming request records, telemetry, Prometheus evidence, manifests, arguments and tool hashes. Add retrieval checks with enough output budget to finish, since the earlier 256-token performance cases largely stopped during reasoning.

No throughput or latency result exists for this host.

### Required decision

Either provide a MetaX C550 server matching the existing deployment, or authorize a PPU compatibility investigation for this exact W8A8 checkpoint. Workspace AGENTS.md requires stopping and asking before unsupported-runtime workarounds.

No credentials were saved. No packages, runtime files, checkpoints, caches or services were changed remotely. No checkpoint integrity checks were performed. No commits were made.

### Follow-up source inspection

Read-only inspection confirmed the checkpoint stores its quantization metadata under `compression_config`, with `quant_method=compressed-tensors`, INT8 static per-channel symmetric weights, and INT8 dynamic per-token symmetric activations. The separate installed `W8A8Int8Config` documents those same numerical schemes and maps ignore lists through the model weight-name mapper. DeepSeek V4 has PPU-specific INT8 weight-loader handling. No runtime override, config edit or model loading was performed.

### Authorization and loader correction

The user authorized PPU adaptation. Subsequent inspection of installed SGLang `model_config.py` found an explicit compatibility map allowing CLI `w8a8_int8` with checkpoint `compressed-tensors` metadata. This supersedes the earlier conclusion that a loader override necessarily requires source changes. The default compressed-tensors selector still rejects PPU INT8 MoE; the supported CLI override is the first trial. RAM staging and initial TP4 eager smoke launch are in progress.

### One-GPU real startup test — 26 October 2026, 21:14 HKT
User authorized attempting startup on the downloaded preview checkpoint before obtaining eight GPUs. Separate /root/deepseek-w8a8/scripts/test_one_gpu_20261026.sh used TP=1, BF16 weights/KV, compressed-tensors, eager execution, 4096 context, offline mode, and verified download guards. Original TP8 launcher and allow_inference=false control remained unchanged. Actual vLLM 0.28.0 MetaX engine initialized and reached DeepseekV4MoE/FusedMoEFactory INT8 create_weights. At 21:14:43, torch.OutOfMemoryError: attempted 2.00 GiB, total 63.59 GiB, free 398.25 MiB, PyTorch allocated 61.61 GiB. Failure occurred during model parameter allocation, before checkpoint tensor loading, KV profiling, or generation; thus does NOT prove those later stages or TP8 collectives. Earlier tiny INT8 GPU kernel passed independently. Process exited; GPU free memory returned to 66,686,615,552 bytes of 68,283,269,120. No patches, installs, deletions, or offloading workarounds attempted. SSH closed. Local raw startup evidence: deployment/onegpu-20261026.log (snapshot includes OOM stack; final API-server exit occurred immediately afterward).
Recommendation: eight C550s in the same instance with TP8 is the next meaningful integration trial. Eight separate one-GPU instances require additional multinode setup and are not equivalent to existing launcher. Full successful inference remains unconfirmed.

## TP8 inference success — 27 October 2026

Started at 01:09 HKT, API ready at 01:23:11 HKT. Eight C550 GPUs detected. Existing vLLM 0.28.0 MetaX environment, TP8, compressed-tensors W8A8, BF16 KV, 4096 context, max_num_seqs=1, eager mode, no speculative decoding. Checkpoint is preview/MTP metax-tech/DeepSeek-V4-Flash-FlexSMQ-AWQ-W8A8, not 0731.

Shared checkpoint: $MODEL_STORE/deepseek-v4-flash-preview-w8a8

All 30 shards loaded successfully in 665.27 seconds. Rank0 model memory 35.51 GiB; available KV cache 15.37 GiB; KV token capacity 25,167. Engine initialization/profile/KV/warmup 94.88 seconds. No OOM or fatal runtime failure occurred.

Health HTTP 200. Chat completions HTTP 200: prompt 'What is 2 + 2? Answer briefly.', max_tokens 128, temperature 0. Returned final answer 4, finish_reason stop, 94 prompt tokens 27 completion tokens, 16.7 seconds client elapsed (~1.62 completion tokens/sec end-to-end; not steady-state decode benchmark). Raw content includes reasoning and </think> before answer, because reasoning parser is not configured. Successful startup and generation are demonstrated; quality, sustained throughput, longer contexts, concurrency, and 0731 remain untested.

Server remains running in tmux deepseek-inference after SSH logout. Local-only endpoint http://127.0.0.1:8000, served model deepseek-v4-flash-w8a8. API server PID 1764, engine 2418, workers 3541–3548 at observation. Log /root/deepseek-w8a8/logs/tp8-20261027.log; response /root/deepseek-w8a8/inference-response-tp8-20261027.json. allow_inference=true. No additional checkpoint download or environment changes.

### 25 October 2026 — primary-agent W8A8 preflight
User authorized primary agent to resume W8A8 compatibility testing in existing container, with no new subagents. This supersedes deployment-stop only for this new W8A8 trial; mixed FP4/FP8 remains stopped.

Exact SSH command succeeded. Installed select_int8_moe_backend was called with 256 experts, six experts/token, hidden 4096, intermediate 2048, BF16 input, SILU, DeepseekV4 routing, TP1 synthetic selector configuration. Default quant keys: static per-channel symmetric INT8 weights; dynamic per-token symmetric INT8 activation. It raised NotImplementedError: No Int8 MoE backend supports the deployment configuration. No backend forced or predicate bypassed. This is a failed configuration gate, not proof every TP8/configuration combination fails. Actual 0731 metadata dimensions/format were not reverified in this trial.

Stopped at this first compatibility failure per user's rule. No GPU kernel run, dependencies installed, weights downloaded, image/runtime modified, or checkpoint-format compatibility established. Remote evidence: /root/w8a8-preflight/selector-result.json. Only personal cache directories and this result were created under /root; environment variables were scoped to interactive shell. Local HF metadata browser request unavailable; no alternate retrieval attempted. Await user authorization for any diagnostic next step (e.g. one reason-only backend-predicate inspection).

### 25 Oct — authorized corrected W8A8 trial stopped during harness inspection
Existing SSH session connected. Successfully imported installed MetaX INT8 oracle and MetaX TritonExperts, and inspected make_int8_moe_quant_config signature. My inspection then requested TritonExperts.supports_quant_scheme, but installed class exposes _supports_quant_scheme instead. Python raised AttributeError. This is my harness/introspection error, NOT an INT8 compatibility rejection. Per stop-on-failure rule no further remote command/test attempted. Vendor selector and tiny GPU execution remain untested; no install or weights download.
Next proposed action requires user authorization: correct that one attribute lookup and continue the originally requested selector/kernel test.

### Authoritative W8A8 test result — 25 October 2026
User authorized correcting routine harness mistakes without asking and continuing the same bounded test. Corrected MetaX W8A8 selector PASS; real tiny GPU kernel PASS; numerical validation PASS.

Normal vllm.plugins.load_general_plugins() initializes the vendor patches/OOT registration, and init_workspace_manager(cuda:0) initializes the normal runtime allocator. The standalone harness initially omitted these startup steps; their exceptions were harness defects, not compatibility failures. No support predicate bypass or site-package edit was used.

- Model-like selector: 256 experts, top 6, H4096, I2048, BF16, TP1; TRITON / vendor TritonExperts.
- Executed GPU0 test: E8, H128, I128, M4, top 6; signed INT8 weights, per-channel scales and dynamic per-token activation quantization.
- Output[4, 128], all finite. Relative RMS error 0.01363430079 (1.36343%) against FP32 dequantized-weight reference; declared limit 5%. Max absolute error 0.0004742746241. Reference does not include activation rounding, so tolerance includes quantization error.
- No full model, TP8 communication, model-size kernel, checkpoint loader integration, or model quality claim. No model weights downloaded, packages installed, image replaced, or environment modified persistently. Test/cache/results remain under /root. Existing shell received root-only cache env variables.
- Local script: deployment/preflight_w8a8_metax.py. Exact result and sanitized log copied locally into deployment/research/w8a8-2026-10-25/vendor-result.json and vendor-run.log.
- W8A8 remains a viable existing-image candidate after this kernel gate. MixedFP4/FP8 deployment remains stopped.

## Model card notes (w8a8-2026-10-25)

---
license: MIT License
tags: []

#model-type:
##如 gpt、phi、llama、chatglm、baichuan 等
#- gpt

#domain:
##如 nlp、cv、audio、multi-modal
#- nlp

#language:
##语言代码列表 https://help.aliyun.com/document_detail/215387.html?spm=a2c4g.11186623.0.0.9f8d7467kni6Aa
#- cn

#metrics:
##如 CIDEr、Blue、ROUGE 等
#- CIDEr

#tags:
##各种自定义，包括 pretrained、fine-tuned、instruction-tuned、RL-tuned 等训练方法和其他
#- pretrained

#tools:
##如 vllm、fastchat、llamacpp、AdaSeq 等
#- vllm
---
#### 当前模型的贡献者未提供更加详细的模型介绍。模型文件和权重，可浏览“模型文件”页面获取。
##### 您可以通过如下git clone命令，或者ModelScope SDK来下载模型

SDK下载
```bash
#安装ModelScope
pip install modelscope
```
```python
#SDK模型下载
from modelscope import snapshot_download
model_dir = snapshot_download('metax-tech/DeepSeek-V4-Flash-FlexSMQ-AWQ-W8A8')
```
Git下载
```
#Git模型下载
git clone https://www.modelscope.cn/metax-tech/DeepSeek-V4-Flash-FlexSMQ-AWQ-W8A8.git
```

<p style="color: lightgrey;">如果您是本模型的贡献者，我们邀请您根据<a href="https://modelscope.cn/docs/ModelScope%E6%A8%A1%E5%9E%8B%E6%8E%A5%E5%85%A5%E6%B5%81%E7%A8%8B%E6%A6%82%E8%A7%88" style="color: lightgrey; text-decoration: underline;">模型贡献文档</a>，及时完善模型卡片内容。</p>

## W8A8 deployment research — 25 October 2026

### Result and correction
The prior preflight imported `select_int8_moe_backend` from `vllm.model_executor.layers.fused_moe.oracle.int8`. MetaX's compressed-tensors MoE implementation imports a separate function from `vllm_metax.model_executor.layers.fused_moe.oracle.int8`. Therefore the upstream-only rejection cannot establish that the vendor loading path fails. No corrected remote test has been executed.

[MetaX compressed-tensors W8A8 MoE source](https://github.com/MetaX-MACA/vLLM-metax/blob/releases/v0.28.0/vllm_metax/registry/quant_config/compressed_tensors_moe/compressed_tensors_moe_w8a8_int8.py)

The correct vendor selector resolves vendor Triton/Batched Triton and batched DeepGEMM experts. A future bounded preflight should use that function, vendor config construction, the real checkpoint settings, and normal plugin initialization. It must verify actual kernel execution and numerical accuracy against a reference, rather than only support predicates. Do not bypass predicates. For TP8, derive per-rank dimensions through the runtime rather than manually copying TP1 dimensions.

[MetaX INT8 selector](https://github.com/MetaX-MACA/vLLM-metax/blob/releases/v0.28.0/vllm_metax/model_executor/layers/fused_moe/oracle/int8.py)

### Concrete vendor checkpoint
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

### Existing image route
Current release notes map vLLM-MetaX 0.28 to MACA 3.8.2.x, Torch 2.10, MCOP 0.4.13, matching the recorded instance family. This supports keeping the image for the corrected preflight. Plugin guidance specifies BF16 full-attention KV and INT8 indexer storage, so copying upstream NVIDIA FP8 KV flags is inappropriate.

[0.28 release notes](https://vllm-metax.readthedocs.io/en/latest/release/0.28.0/index.html)
[DeepSeek-V4 vendor implementation notes](https://github.com/MetaX-MACA/vLLM-metax/blob/releases/v0.28.0/vllm_metax/models/deepseek_v4/README.md)

After a corrected synthetic test and loader/config inspection pass, an initial inference attempt should use the vendor artifact, TP8, BF16 KV, small context/concurrency, eager mode, and no speculative decoding. This conservative starting point is our proposal, not a vendor-tested command. Do not force SGLang's `w8a8_int8` flag into vLLM; retain the checkpoint's compressed-tensors metadata.

### Vendor SGLang alternative
The release/v0.5.19 manual documents Flash W8A8 on eight MXC5XX/MXC600 cards: TP8, BF16 KV, `--quantization w8a8_int8`, and MTP EAGLE213. It requires a matching vendor environment. Its model-table link is generic, so the exact SGLang checkpoint pairing still needs confirmation. Installing generic PyPI SGLang into the current base is not validated by this recipe.

[Vendor SGLang manual, section 3.3.2](https://github.com/MetaX-MACA/sglang/blob/release/v0.5.19/docs/docs/basic_usage/metax_popular_model_usage.md#332-deepseek-v4-flash-w8a8mxc5xxmxc600tp8mtp213)

### Current state
Research only this turn; no server changes or subagents. Earlier upstream preflight remains evidence of that entrypoint only. Next proposed experiment: corrected MetaX selector plus tiny W8A8 execution. User's stop-on-failure preference remains in force.

## Model card notes (0731-compat-2026-10-26)

---
license: Apache License 2.0
tags: []

#model-type:
##如 gpt、phi、llama、chatglm、baichuan 等
#- gpt

#domain:
##如 nlp、cv、audio、multi-modal
#- nlp

#language:
##语言代码列表 https://help.aliyun.com/document_detail/215387.html?spm=a2c4g.11186623.0.0.9f8d7467kni6Aa
#- cn 

#metrics:
##如 CIDEr、Blue、ROUGE 等
#- CIDEr

#tags:
##各种自定义，包括 pretrained、fine-tuned、instruction-tuned、RL-tuned 等训练方法和其他
#- pretrained

#tools:
##如 vllm、fastchat、llamacpp、AdaSeq 等
#- vllm
---
#### 当前模型的贡献者未提供更加详细的模型介绍。模型文件和权重，可浏览“模型文件”页面获取。
##### 您可以通过如下git clone命令，或者ModelScope SDK来下载模型

SDK下载
```bash
#安装ModelScope
pip install modelscope
```
```python
#SDK模型下载
from modelscope import snapshot_download
model_dir = snapshot_download('hygon/DeepSeek-V4-Flash-0731-Channel-INT8-w8a8')
```
Git下载
```
#Git模型下载
git clone https://www.modelscope.cn/hygon/DeepSeek-V4-Flash-0731-Channel-INT8-w8a8.git
```

<p style="color: lightgrey;">如果您是本模型的贡献者，我们邀请您根据<a href="https://modelscope.cn/docs/ModelScope%E6%A8%A1%E5%9E%8B%E6%8E%A5%E5%85%A5%E6%B5%81%E7%A8%8B%E6%A6%82%E8%A7%88" style="color: lightgrey; text-decoration: underline;">模型贡献文档</a>，及时完善模型卡片内容。</p>

## Deployment notes

Dated records of earlier deployments. The ports, process IDs and RAM copies they name were current on those dates only.

### PPU W8A8 deployment, 15 November 2026

SSH port <n> has four PPU-ZW810 devices and uses installed SGLang, FP8 KV and a 224-request cap. The service remains live after 68 audited benchmark cases, including a full warmed concurrency repeat and focused context repeats. The C550 controller commands above apply to MetaX hosts; the [PPU report](../../results/20261115-ppu-zw810-deepseek-v4-flash-0731-vllm/README.md) contains the tested PPU command, RAM recovery procedure, updated plots and benchmark evidence.

### W4A8 deployment — 15 November 2026

SSH port <n> has four C550 64 GiB GPUs, stock MetaX vLLM 0.28, and a live READY RAM stage for `deepseek-v4-flash-0731-w4a8`. Arithmetic acceptance passed and the complete performance matrix reached 3,160 generated tok/s and 1M context without preemptions. All 80 uncapped general-prompt responses finished. Dedicated single-client 32K retrieval scored 0/4; the user stopped further tests after diagnosis and an uncapped request. The API remains healthy. See the [W4A8 report](../../results/20261115-c550-deepseek-v4-flash-0731-w4a8/README.md) for exact outcomes and remaining coverage.

```bash
cd /root/deepseek-w8a8
MODEL=deepseek-v4-flash-0731-w4a8 bash dsctl.sh status
MODEL=deepseek-v4-flash-0731-w4a8 bash dsctl.sh start
MODEL=deepseek-v4-flash-0731-w4a8 bash dsctl.sh test
nvtop
```

The W4A8 profile selects TP4, BF16 KV, a 1,048,576-token limit, 256 running sequences, 4,096 batched tokens, 0.85 GPU memory utilization, async scheduling and decode graphs. At 384 clients, its sequence cap causes long queues; 256 clients gave similar aggregate output with much lower p95 TTFT. DSpark is disabled. The user-authorized full Ubuntu upgrade completed without removals; MACA 3.8.2.6 and KMD 3.8.30 remain unchanged. C550-enabled nvtop 3.3.2 is installed.

### W8A8 deployment — 13 November 2026

The 0731 W8A8 profile is running on SSH port <n>, from the RAM copy `model-ram-deepseek-v4-flash-0731-w8a8-20261113-130830` (keeper PID 1297424; the GLM RAM copy, keeper 21545, is also kept). On the server, use:

```bash
cd /root/deepseek-w8a8
MODEL=deepseek-v4-flash-0731-w8a8 ./dsctl.sh status
MODEL=deepseek-v4-flash-0731-w8a8 ./dsctl.sh start
MODEL=deepseek-v4-flash-0731-w8a8 ./dsctl.sh test
```

The profile is tuned for throughput: context 1,048,576, `MAX_NUM_SEQS=384`, `GPU_MEM_UTIL=0.90`, `--async-scheduling`, graph decode. It reached 3,753 output tok/s with 384 concurrent short requests, against 2,948 for the earlier 504-sequence, 0.85 profile ([results](../../results/20261113-c550-deepseek-v4-flash-0731-throughput-tuning/README.md)). To connect from the PC, forward port 8000 with `ssh -L 8000:127.0.0.1:8000 -p <n> root@<ssh-host>`; use model `deepseek-v4-flash-0731-w8a8` at `http://127.0.0.1:8000/v1`.

The older `deepseek-v4-flash-w8a8` profile is the preview checkpoint.

- Verified 28 October 2026 on the server: `start` was ready in 110 seconds from the RAM copy, `test` answered 258, and `stop` finished in 12 seconds.
- The 510 GB DeepSeek V4.1 checkpoint was fetched on 28–29 October with the workspace's own downloader, which `ms-hub` replaced on 29 October. The copy helper ran inside the GLM bootstrap on 28 October.
- Verified 29 October on real servers: `bootstrap.sh` and `--update` on the DeepSeek instance; a copy-helper round trip of 39 files on the GLM MetaX instance; an `ms-hub` download on the CPU-only downloader that resumed after its process was killed and passed SHA-256; the apt package step on all four instances (9 to 61 seconds each).
- Not working since 29 October on the instance named `ds-v41-flash-inference-metax`: vLLM exits at startup because its `vllm_metax 0.32.0+maca3.9.1.6` plugin imports `vllm.models.qwen4_exp.config`, which that image's `vllm 0.32.0+empty` does not have. Unresolved.
