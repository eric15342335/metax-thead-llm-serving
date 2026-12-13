# GLM-5.3-Flash W8A8 execution dossier
Workspace root is <workspace>. Commands and configuration below are historical records. No conversion of the requested orcarouter checkpoint is evidenced.
## 1. Environment and hardware
Measured on the sweep, projects/glm/evidence/glm53-flash-zw810-rerun-20261122/sweep-start.log:
~~~text
          "PPU_VERSION": "202610070948",
          "CUDA_SDK_VER": "cuda-13.0",
          "PPU_SDK": "/usr/local/PPU_SDK",
          "CUDA_HOME": "/usr/local/PPU_SDK/CUDA_SDK"
          "kernel": "5.15.0-119-generic",
          "/sys/module/alixpu/version": "1.5.3-5239a4",
            "VERSION=\"24.04.2 LTS (Noble Numbat)\""
        "version_output": "T-Head ppu-smi version v1.31\nBuild date: Sep 29 2026, 22:07:29\nCode node: 02c5062"
        "version_output": "hgcc(HGGC C/C++ Compiler)\nRelease version 2.2.0-663c22\nRuntime API version v3\nBuilt on Sep 29 2026 at 19:25:03"
        "version_output": "nvcc: NVIDIA (R) Cuda compiler driver\nCopyright (c) 2005-2024 NVIDIA Corporation\nBuilt on Thu_Jun__6_02:18:23_PDT_2024\nCuda compilation tools, release 13.0, V13.0.0"
        "module": "torch",
        "version": "2.11.0",
          "module": "torch",
          "version": "2.11.0",
        "name": "PPU-ZW810",
        "total_memory_bytes": 103079215104,
device_props.name:PPU-ZW810
~~~
Firmware, OCI image tag/digest, full default ppu-smi screen from the measured sweep, pip list versions for qlean, sglang, sgl_kernel, torch, transformers, acext, deep_gemm, flash_mla, flash_kda / fla, ultra_ep and tilelang: NOT FOUND IN WORKSPACE. Imported torch reports 2.11.0. The chart labels SGLang 0.5.17; server-info reports 0.0.0.dev0. Source receipt in projects/glm/docs/research.md identifies t-head/sglang-for-sail commit e62cdd0084212b7cb535b7de645fc985df9c3dca. ZW810E in vendor compatibility research is distinct from the SM80 ZW810 reported by this runtime.
Exact topology: projects/glm/evidence/20261122-zw810/pccl.tar member topology.txt
~~~text
         PPU0    PPU1    PPU2    PPU3    PPU4    PPU5    PPU6    PPU7    CPU Affinity    NUMA Affinity   PPU NUMA ID 
 PPU0    X       ICN1    ICN1    ICN1    SYS     SYS     ICN1    SYS     0-47,96-143     0-1             0           
 PPU1    ICN1    X       ICN1    ICN1    SYS     SYS     SYS     ICN1    0-47,96-143     0-1             0           
 PPU2    ICN1    ICN1    X       ICN1    ICN1    SYS     SYS     SYS     0-47,96-143     0-1             1           
 PPU3    ICN1    ICN1    ICN1    X       SYS     ICN1    SYS     SYS     0-47,96-143     0-1             1           
 PPU4    SYS     SYS     ICN1    SYS     X       ICN1    ICN1    ICN1    48-95,144-191   2-3             2           
 PPU5    SYS     SYS     SYS     ICN1    ICN1    X       ICN1    ICN1    48-95,144-191   2-3             2           
 PPU6    ICN1    SYS     SYS     SYS     ICN1    ICN1    X       ICN1    48-95,144-191   2-3             3           
 PPU7    SYS     ICN1    SYS     SYS     ICN1    ICN1    ICN1    X       48-95,144-191   2-3             3           

Legend:

  X    = Self
  SYS  = Connection traversing PCIe as well as the SMP interconnect between NUMA nodes (e.g., QPI/UPI)
  NODE = Connection traversing PCIe as well as the interconnect between PCIe Host Bridges within a NUMA node
  PHB  = Connection traversing PCIe as well as a PCIe Host Bridge (typically the CPU)
  PXB  = Connection traversing multiple PCIe bridges (without traversing the PCIe Host Bridge)
  PIX  = Connection traversing at most a single PCIe bridge
  ICN# = Connection traversing a bonded set of # ICN links

PPU Rear Group:

  Rear ID 0: PPU 0,1,2,3,4,5,6,7
~~~
## 2. Tooling and budget
T-HEAD/GLM-5.3-Flash-Quant-W-INT8-PerChannel-A-INT8-PerToken revision 9f7ff65febc8bb3f423972561030366e0a6e8dfa was downloaded already quantized. Local evidence for the producer tool/version, conversion CLI, modifier recipe, --mix_path, CPU/GPU conversion, conversion RAM, VRAM, temporary disk and elapsed time: NOT FOUND IN WORKSPACE. The 311 s RAM stage copied existing weights.
Publisher description and exact exclusions follow. Source: projects/glm/evidence/evidence-initial.tar.gz members models/README.md and models/config.json.
# Model Overview

- **Model Architecture:** GlmMoeDsaForCausalLM
  - **Input:** Image-Text
  - **Output:** Text
- **Inference Engine:** [SGLang](https://docs.sglang.io/)
- **Quantization:**
  - **dense (layers 0-2):** `up_proj`, `gate_proj`, `down_proj`
    - **Weight quantization:** INT8, Static, Per-Channel
    - **Activation quantization:** INT8, Dynamic, Per-Token
  - **moe:** `up_proj`, `gate_proj`, `down_proj`
    - **Weight quantization:** INT8, Static, Per-Channel
    - **Activation quantization:** INT8, Dynamic, Per-Token
  - **shared_experts:** `up_proj`, `gate_proj`, `down_proj` 
    - **Weight quantization:** INT8, Static, Per-Channel
    - **Activation quantization:** INT8, Dynamic, Per-Token
  - **self_attn:** `q_a_proj`, `q_b_proj`, `kv_a_proj_with_mqa`, `o_proj`
    - **Weight quantization:** INT8, Static, Per-Channel
    - **Activation quantization:** INT8, Dynamic, Per-Token

This model was built with GLM-5.3-Flash model by applying W8A8-INT8 quantization.

# Deployment
### Use with SGLang
KDA o_proj appears in the literal ignore list; DSA o_proj does not. DSA kv_b_proj and three named indexer projections are excluded. No blanket self_attn, visual or layer 45 exclusion appears. Layer 45 has six named exclusions. Its lexical payload is 7501159040 bytes. Exact dtype proof for forget_gate.*, hc_*, attn_hc and ffn_hc: NOT FOUND IN WORKSPACE. A Linear target does not determine how bare parameters are stored.
## 3. Exact output metadata and packaging
~~~json
  "quantization_config": {
    "config_groups": {
      "W8A8": {
        "format": "int-quantized",
        "input_activations": {
          "actorder": null,
          "block_structure": null,
          "dynamic": true,
          "group_size": null,
          "num_bits": 8,
          "observer": null,
          "observer_kwargs": {},
          "strategy": "token",
          "symmetric": true,
          "type": "int"
        },
        "output_activations": null,
        "targets": [
          "Linear"
        ],
        "weights": {
          "actorder": null,
          "block_structure": null,
          "dynamic": false,
          "group_size": null,
          "num_bits": 8,
          "observer": "static_minmax",
          "observer_kwargs": {},
          "strategy": "channel",
          "symmetric": true,
          "type": "int"
        }
      }
    },
    "format": "int-quantized",
    "global_compression_ratio": null,
    "ignore": [
      "lm_head",
      "model.language_model.embed_tokens",
      "model.language_model.layers.0.self_attn.b_proj",
      "model.language_model.layers.0.self_attn.f_a_proj",
      "model.language_model.layers.0.self_attn.f_b_proj",
      "model.language_model.layers.0.self_attn.g_a_proj",
      "model.language_model.layers.0.self_attn.g_b_proj",
      "model.language_model.layers.0.self_attn.k_conv1d",
      "model.language_model.layers.0.self_attn.k_proj",
      "model.language_model.layers.0.self_attn.o_proj",
      "model.language_model.layers.0.self_attn.q_conv1d",
      "model.language_model.layers.0.self_attn.q_proj",
      "model.language_model.layers.0.self_attn.v_conv1d",
      "model.language_model.layers.0.self_attn.v_proj",
      "model.language_model.layers.1.self_attn.b_proj",
      "model.language_model.layers.1.self_attn.f_a_proj",
      "model.language_model.layers.1.self_attn.f_b_proj",
      "model.language_model.layers.1.self_attn.g_a_proj",
      "model.language_model.layers.1.self_attn.g_b_proj",
      "model.language_model.layers.1.self_attn.k_conv1d",
      "model.language_model.layers.1.self_attn.k_proj",
      "model.language_model.layers.1.self_attn.o_proj",
      "model.language_model.layers.1.self_attn.q_conv1d",
      "model.language_model.layers.1.self_attn.q_proj",
      "model.language_model.layers.1.self_attn.v_conv1d",
      "model.language_model.layers.1.self_attn.v_proj",
      "model.language_model.layers.10.mlp.gate",
      "model.language_model.layers.10.self_attn.b_proj",
      "model.language_model.layers.10.self_attn.f_a_proj",
      "model.language_model.layers.10.self_attn.f_b_proj",
      "model.language_model.layers.10.self_attn.g_a_proj",
      "model.language_model.layers.10.self_attn.g_b_proj",
      "model.language_model.layers.10.self_attn.k_conv1d",
      "model.language_model.layers.10.self_attn.k_proj",
      "model.language_model.layers.10.self_attn.o_proj",
      "model.language_model.layers.10.self_attn.q_conv1d",
      "model.language_model.layers.10.self_attn.q_proj",
      "model.language_model.layers.10.self_attn.v_conv1d",
      "model.language_model.layers.10.self_attn.v_proj",
      "model.language_model.layers.11.mlp.gate",
      "model.language_model.layers.11.self_attn.indexer.weights_proj",
      "model.language_model.layers.11.self_attn.indexer.wk",
      "model.language_model.layers.11.self_attn.indexer.wq_b",
      "model.language_model.layers.11.self_attn.kv_b_proj",
      "model.language_model.layers.12.mlp.gate",
      "model.language_model.layers.12.self_attn.b_proj",
      "model.language_model.layers.12.self_attn.f_a_proj",
      "model.language_model.layers.12.self_attn.f_b_proj",
      "model.language_model.layers.12.self_attn.g_a_proj",
      "model.language_model.layers.12.self_attn.g_b_proj",
      "model.language_model.layers.12.self_attn.k_conv1d",
      "model.language_model.layers.12.self_attn.k_proj",
      "model.language_model.layers.12.self_attn.o_proj",
      "model.language_model.layers.12.self_attn.q_conv1d",
      "model.language_model.layers.12.self_attn.q_proj",
      "model.language_model.layers.12.self_attn.v_conv1d",
      "model.language_model.layers.12.self_attn.v_proj",
      "model.language_model.layers.13.mlp.gate",
      "model.language_model.layers.13.self_attn.b_proj",
      "model.language_model.layers.13.self_attn.f_a_proj",
      "model.language_model.layers.13.self_attn.f_b_proj",
      "model.language_model.layers.13.self_attn.g_a_proj",
      "model.language_model.layers.13.self_attn.g_b_proj",
      "model.language_model.layers.13.self_attn.k_conv1d",
      "model.language_model.layers.13.self_attn.k_proj",
      "model.language_model.layers.13.self_attn.o_proj",
      "model.language_model.layers.13.self_attn.q_conv1d",
      "model.language_model.layers.13.self_attn.q_proj",
      "model.language_model.layers.13.self_attn.v_conv1d",
      "model.language_model.layers.13.self_attn.v_proj",
      "model.language_model.layers.14.mlp.gate",
      "model.language_model.layers.14.self_attn.b_proj",
      "model.language_model.layers.14.self_attn.f_a_proj",
      "model.language_model.layers.14.self_attn.f_b_proj",
      "model.language_model.layers.14.self_attn.g_a_proj",
      "model.language_model.layers.14.self_attn.g_b_proj",
      "model.language_model.layers.14.self_attn.k_conv1d",
      "model.language_model.layers.14.self_attn.k_proj",
      "model.language_model.layers.14.self_attn.o_proj",
      "model.language_model.layers.14.self_attn.q_conv1d",
      "model.language_model.layers.14.self_attn.q_proj",
      "model.language_model.layers.14.self_attn.v_conv1d",
      "model.language_model.layers.14.self_attn.v_proj",
      "model.language_model.layers.15.mlp.gate",
      "model.language_model.layers.15.self_attn.indexer.weights_proj",
      "model.language_model.layers.15.self_attn.indexer.wk",
      "model.language_model.layers.15.self_attn.indexer.wq_b",
      "model.language_model.layers.15.self_attn.kv_b_proj",
      "model.language_model.layers.16.mlp.gate",
      "model.language_model.layers.16.self_attn.b_proj",
      "model.language_model.layers.16.self_attn.f_a_proj",
      "model.language_model.layers.16.self_attn.f_b_proj",
      "model.language_model.layers.16.self_attn.g_a_proj",
      "model.language_model.layers.16.self_attn.g_b_proj",
      "model.language_model.layers.16.self_attn.k_conv1d",
      "model.language_model.layers.16.self_attn.k_proj",
      "model.language_model.layers.16.self_attn.o_proj",
      "model.language_model.layers.16.self_attn.q_conv1d",
      "model.language_model.layers.16.self_attn.q_proj",
      "model.language_model.layers.16.self_attn.v_conv1d",
      "model.language_model.layers.16.self_attn.v_proj",
      "model.language_model.layers.17.mlp.gate",
      "model.language_model.layers.17.self_attn.b_proj",
      "model.language_model.layers.17.self_attn.f_a_proj",
      "model.language_model.layers.17.self_attn.f_b_proj",
      "model.language_model.layers.17.self_attn.g_a_proj",
      "model.language_model.layers.17.self_attn.g_b_proj",
      "model.language_model.layers.17.self_attn.k_conv1d",
      "model.language_model.layers.17.self_attn.k_proj",
      "model.language_model.layers.17.self_attn.o_proj",
      "model.language_model.layers.17.self_attn.q_conv1d",
      "model.language_model.layers.17.self_attn.q_proj",
      "model.language_model.layers.17.self_attn.v_conv1d",
      "model.language_model.layers.17.self_attn.v_proj",
      "model.language_model.layers.18.mlp.gate",
      "model.language_model.layers.18.self_attn.b_proj",
      "model.language_model.layers.18.self_attn.f_a_proj",
      "model.language_model.layers.18.self_attn.f_b_proj",
      "model.language_model.layers.18.self_attn.g_a_proj",
      "model.language_model.layers.18.self_attn.g_b_proj",
      "model.language_model.layers.18.self_attn.k_conv1d",
      "model.language_model.layers.18.self_attn.k_proj",
      "model.language_model.layers.18.self_attn.o_proj",
      "model.language_model.layers.18.self_attn.q_conv1d",
      "model.language_model.layers.18.self_attn.q_proj",
      "model.language_model.layers.18.self_attn.v_conv1d",
      "model.language_model.layers.18.self_attn.v_proj",
      "model.language_model.layers.19.mlp.gate",
      "model.language_model.layers.19.self_attn.indexer.weights_proj",
      "model.language_model.layers.19.self_attn.indexer.wk",
      "model.language_model.layers.19.self_attn.indexer.wq_b",
      "model.language_model.layers.19.self_attn.kv_b_proj",
      "model.language_model.layers.2.self_attn.b_proj",
      "model.language_model.layers.2.self_attn.f_a_proj",
      "model.language_model.layers.2.self_attn.f_b_proj",
      "model.language_model.layers.2.self_attn.g_a_proj",
      "model.language_model.layers.2.self_attn.g_b_proj",
      "model.language_model.layers.2.self_attn.k_conv1d",
      "model.language_model.layers.2.self_attn.k_proj",
      "model.language_model.layers.2.self_attn.o_proj",
      "model.language_model.layers.2.self_attn.q_conv1d",
      "model.language_model.layers.2.self_attn.q_proj",
      "model.language_model.layers.2.self_attn.v_conv1d",
      "model.language_model.layers.2.self_attn.v_proj",
      "model.language_model.layers.20.mlp.gate",
      "model.language_model.layers.20.self_attn.b_proj",
      "model.language_model.layers.20.self_attn.f_a_proj",
      "model.language_model.layers.20.self_attn.f_b_proj",
      "model.language_model.layers.20.self_attn.g_a_proj",
      "model.language_model.layers.20.self_attn.g_b_proj",
      "model.language_model.layers.20.self_attn.k_conv1d",
      "model.language_model.layers.20.self_attn.k_proj",
      "model.language_model.layers.20.self_attn.o_proj",
      "model.language_model.layers.20.self_attn.q_conv1d",
      "model.language_model.layers.20.self_attn.q_proj",
      "model.language_model.layers.20.self_attn.v_conv1d",
      "model.language_model.layers.20.self_attn.v_proj",
      "model.language_model.layers.21.mlp.gate",
      "model.language_model.layers.21.self_attn.b_proj",
      "model.language_model.layers.21.self_attn.f_a_proj",
      "model.language_model.layers.21.self_attn.f_b_proj",
      "model.language_model.layers.21.self_attn.g_a_proj",
      "model.language_model.layers.21.self_attn.g_b_proj",
      "model.language_model.layers.21.self_attn.k_conv1d",
      "model.language_model.layers.21.self_attn.k_proj",
      "model.language_model.layers.21.self_attn.o_proj",
      "model.language_model.layers.21.self_attn.q_conv1d",
      "model.language_model.layers.21.self_attn.q_proj",
      "model.language_model.layers.21.self_attn.v_conv1d",
      "model.language_model.layers.21.self_attn.v_proj",
      "model.language_model.layers.22.mlp.gate",
      "model.language_model.layers.22.self_attn.b_proj",
      "model.language_model.layers.22.self_attn.f_a_proj",
      "model.language_model.layers.22.self_attn.f_b_proj",
      "model.language_model.layers.22.self_attn.g_a_proj",
      "model.language_model.layers.22.self_attn.g_b_proj",
      "model.language_model.layers.22.self_attn.k_conv1d",
      "model.language_model.layers.22.self_attn.k_proj",
      "model.language_model.layers.22.self_attn.o_proj",
      "model.language_model.layers.22.self_attn.q_conv1d",
      "model.language_model.layers.22.self_attn.q_proj",
      "model.language_model.layers.22.self_attn.v_conv1d",
      "model.language_model.layers.22.self_attn.v_proj",
      "model.language_model.layers.23.mlp.gate",
      "model.language_model.layers.23.self_attn.indexer.weights_proj",
      "model.language_model.layers.23.self_attn.indexer.wk",
      "model.language_model.layers.23.self_attn.indexer.wq_b",
      "model.language_model.layers.23.self_attn.kv_b_proj",
      "model.language_model.layers.24.mlp.gate",
      "model.language_model.layers.24.self_attn.b_proj",
      "model.language_model.layers.24.self_attn.f_a_proj",
      "model.language_model.layers.24.self_attn.f_b_proj",
      "model.language_model.layers.24.self_attn.g_a_proj",
      "model.language_model.layers.24.self_attn.g_b_proj",
      "model.language_model.layers.24.self_attn.k_conv1d",
      "model.language_model.layers.24.self_attn.k_proj",
      "model.language_model.layers.24.self_attn.o_proj",
      "model.language_model.layers.24.self_attn.q_conv1d",
      "model.language_model.layers.24.self_attn.q_proj",
      "model.language_model.layers.24.self_attn.v_conv1d",
      "model.language_model.layers.24.self_attn.v_proj",
      "model.language_model.layers.25.mlp.gate",
      "model.language_model.layers.25.self_attn.b_proj",
      "model.language_model.layers.25.self_attn.f_a_proj",
      "model.language_model.layers.25.self_attn.f_b_proj",
      "model.language_model.layers.25.self_attn.g_a_proj",
      "model.language_model.layers.25.self_attn.g_b_proj",
      "model.language_model.layers.25.self_attn.k_conv1d",
      "model.language_model.layers.25.self_attn.k_proj",
      "model.language_model.layers.25.self_attn.o_proj",
      "model.language_model.layers.25.self_attn.q_conv1d",
      "model.language_model.layers.25.self_attn.q_proj",
      "model.language_model.layers.25.self_attn.v_conv1d",
      "model.language_model.layers.25.self_attn.v_proj",
      "model.language_model.layers.26.mlp.gate",
      "model.language_model.layers.26.self_attn.b_proj",
      "model.language_model.layers.26.self_attn.f_a_proj",
      "model.language_model.layers.26.self_attn.f_b_proj",
      "model.language_model.layers.26.self_attn.g_a_proj",
      "model.language_model.layers.26.self_attn.g_b_proj",
      "model.language_model.layers.26.self_attn.k_conv1d",
      "model.language_model.layers.26.self_attn.k_proj",
      "model.language_model.layers.26.self_attn.o_proj",
      "model.language_model.layers.26.self_attn.q_conv1d",
      "model.language_model.layers.26.self_attn.q_proj",
      "model.language_model.layers.26.self_attn.v_conv1d",
      "model.language_model.layers.26.self_attn.v_proj",
      "model.language_model.layers.27.mlp.gate",
      "model.language_model.layers.27.self_attn.indexer.weights_proj",
      "model.language_model.layers.27.self_attn.indexer.wk",
      "model.language_model.layers.27.self_attn.indexer.wq_b",
      "model.language_model.layers.27.self_attn.kv_b_proj",
      "model.language_model.layers.28.mlp.gate",
      "model.language_model.layers.28.self_attn.b_proj",
      "model.language_model.layers.28.self_attn.f_a_proj",
      "model.language_model.layers.28.self_attn.f_b_proj",
      "model.language_model.layers.28.self_attn.g_a_proj",
      "model.language_model.layers.28.self_attn.g_b_proj",
      "model.language_model.layers.28.self_attn.k_conv1d",
      "model.language_model.layers.28.self_attn.k_proj",
      "model.language_model.layers.28.self_attn.o_proj",
      "model.language_model.layers.28.self_attn.q_conv1d",
      "model.language_model.layers.28.self_attn.q_proj",
      "model.language_model.layers.28.self_attn.v_conv1d",
      "model.language_model.layers.28.self_attn.v_proj",
      "model.language_model.layers.29.mlp.gate",
      "model.language_model.layers.29.self_attn.b_proj",
      "model.language_model.layers.29.self_attn.f_a_proj",
      "model.language_model.layers.29.self_attn.f_b_proj",
      "model.language_model.layers.29.self_attn.g_a_proj",
      "model.language_model.layers.29.self_attn.g_b_proj",
      "model.language_model.layers.29.self_attn.k_conv1d",
      "model.language_model.layers.29.self_attn.k_proj",
      "model.language_model.layers.29.self_attn.o_proj",
      "model.language_model.layers.29.self_attn.q_conv1d",
      "model.language_model.layers.29.self_attn.q_proj",
      "model.language_model.layers.29.self_attn.v_conv1d",
      "model.language_model.layers.29.self_attn.v_proj",
      "model.language_model.layers.3.mlp.gate",
      "model.language_model.layers.3.self_attn.indexer.weights_proj",
      "model.language_model.layers.3.self_attn.indexer.wk",
      "model.language_model.layers.3.self_attn.indexer.wq_b",
      "model.language_model.layers.3.self_attn.kv_b_proj",
      "model.language_model.layers.30.mlp.gate",
      "model.language_model.layers.30.self_attn.b_proj",
      "model.language_model.layers.30.self_attn.f_a_proj",
      "model.language_model.layers.30.self_attn.f_b_proj",
      "model.language_model.layers.30.self_attn.g_a_proj",
      "model.language_model.layers.30.self_attn.g_b_proj",
      "model.language_model.layers.30.self_attn.k_conv1d",
      "model.language_model.layers.30.self_attn.k_proj",
      "model.language_model.layers.30.self_attn.o_proj",
      "model.language_model.layers.30.self_attn.q_conv1d",
      "model.language_model.layers.30.self_attn.q_proj",
      "model.language_model.layers.30.self_attn.v_conv1d",
      "model.language_model.layers.30.self_attn.v_proj",
      "model.language_model.layers.31.mlp.gate",
      "model.language_model.layers.31.self_attn.indexer.weights_proj",
      "model.language_model.layers.31.self_attn.indexer.wk",
      "model.language_model.layers.31.self_attn.indexer.wq_b",
      "model.language_model.layers.31.self_attn.kv_b_proj",
      "model.language_model.layers.32.mlp.gate",
      "model.language_model.layers.32.self_attn.b_proj",
      "model.language_model.layers.32.self_attn.f_a_proj",
      "model.language_model.layers.32.self_attn.f_b_proj",
      "model.language_model.layers.32.self_attn.g_a_proj",
      "model.language_model.layers.32.self_attn.g_b_proj",
      "model.language_model.layers.32.self_attn.k_conv1d",
      "model.language_model.layers.32.self_attn.k_proj",
      "model.language_model.layers.32.self_attn.o_proj",
      "model.language_model.layers.32.self_attn.q_conv1d",
      "model.language_model.layers.32.self_attn.q_proj",
      "model.language_model.layers.32.self_attn.v_conv1d",
      "model.language_model.layers.32.self_attn.v_proj",
      "model.language_model.layers.33.mlp.gate",
      "model.language_model.layers.33.self_attn.b_proj",
      "model.language_model.layers.33.self_attn.f_a_proj",
      "model.language_model.layers.33.self_attn.f_b_proj",
      "model.language_model.layers.33.self_attn.g_a_proj",
      "model.language_model.layers.33.self_attn.g_b_proj",
      "model.language_model.layers.33.self_attn.k_conv1d",
      "model.language_model.layers.33.self_attn.k_proj",
      "model.language_model.layers.33.self_attn.o_proj",
      "model.language_model.layers.33.self_attn.q_conv1d",
      "model.language_model.layers.33.self_attn.q_proj",
      "model.language_model.layers.33.self_attn.v_conv1d",
      "model.language_model.layers.33.self_attn.v_proj",
      "model.language_model.layers.34.mlp.gate",
      "model.language_model.layers.34.self_attn.b_proj",
      "model.language_model.layers.34.self_attn.f_a_proj",
      "model.language_model.layers.34.self_attn.f_b_proj",
      "model.language_model.layers.34.self_attn.g_a_proj",
      "model.language_model.layers.34.self_attn.g_b_proj",
      "model.language_model.layers.34.self_attn.k_conv1d",
      "model.language_model.layers.34.self_attn.k_proj",
      "model.language_model.layers.34.self_attn.o_proj",
      "model.language_model.layers.34.self_attn.q_conv1d",
      "model.language_model.layers.34.self_attn.q_proj",
      "model.language_model.layers.34.self_attn.v_conv1d",
      "model.language_model.layers.34.self_attn.v_proj",
      "model.language_model.layers.35.mlp.gate",
      "model.language_model.layers.35.self_attn.indexer.weights_proj",
      "model.language_model.layers.35.self_attn.indexer.wk",
      "model.language_model.layers.35.self_attn.indexer.wq_b",
      "model.language_model.layers.35.self_attn.kv_b_proj",
      "model.language_model.layers.36.mlp.gate",
      "model.language_model.layers.36.self_attn.b_proj",
      "model.language_model.layers.36.self_attn.f_a_proj",
      "model.language_model.layers.36.self_attn.f_b_proj",
      "model.language_model.layers.36.self_attn.g_a_proj",
      "model.language_model.layers.36.self_attn.g_b_proj",
      "model.language_model.layers.36.self_attn.k_conv1d",
      "model.language_model.layers.36.self_attn.k_proj",
      "model.language_model.layers.36.self_attn.o_proj",
      "model.language_model.layers.36.self_attn.q_conv1d",
      "model.language_model.layers.36.self_attn.q_proj",
      "model.language_model.layers.36.self_attn.v_conv1d",
      "model.language_model.layers.36.self_attn.v_proj",
      "model.language_model.layers.37.mlp.gate",
      "model.language_model.layers.37.self_attn.b_proj",
      "model.language_model.layers.37.self_attn.f_a_proj",
      "model.language_model.layers.37.self_attn.f_b_proj",
      "model.language_model.layers.37.self_attn.g_a_proj",
      "model.language_model.layers.37.self_attn.g_b_proj",
      "model.language_model.layers.37.self_attn.k_conv1d",
      "model.language_model.layers.37.self_attn.k_proj",
      "model.language_model.layers.37.self_attn.o_proj",
      "model.language_model.layers.37.self_attn.q_conv1d",
      "model.language_model.layers.37.self_attn.q_proj",
      "model.language_model.layers.37.self_attn.v_conv1d",
      "model.language_model.layers.37.self_attn.v_proj",
      "model.language_model.layers.38.mlp.gate",
      "model.language_model.layers.38.self_attn.b_proj",
      "model.language_model.layers.38.self_attn.f_a_proj",
      "model.language_model.layers.38.self_attn.f_b_proj",
      "model.language_model.layers.38.self_attn.g_a_proj",
      "model.language_model.layers.38.self_attn.g_b_proj",
      "model.language_model.layers.38.self_attn.k_conv1d",
      "model.language_model.layers.38.self_attn.k_proj",
      "model.language_model.layers.38.self_attn.o_proj",
      "model.language_model.layers.38.self_attn.q_conv1d",
      "model.language_model.layers.38.self_attn.q_proj",
      "model.language_model.layers.38.self_attn.v_conv1d",
      "model.language_model.layers.38.self_attn.v_proj",
      "model.language_model.layers.39.mlp.gate",
      "model.language_model.layers.39.self_attn.indexer.weights_proj",
      "model.language_model.layers.39.self_attn.indexer.wk",
      "model.language_model.layers.39.self_attn.indexer.wq_b",
      "model.language_model.layers.39.self_attn.kv_b_proj",
      "model.language_model.layers.4.mlp.gate",
      "model.language_model.layers.4.self_attn.b_proj",
      "model.language_model.layers.4.self_attn.f_a_proj",
      "model.language_model.layers.4.self_attn.f_b_proj",
      "model.language_model.layers.4.self_attn.g_a_proj",
      "model.language_model.layers.4.self_attn.g_b_proj",
      "model.language_model.layers.4.self_attn.k_conv1d",
      "model.language_model.layers.4.self_attn.k_proj",
      "model.language_model.layers.4.self_attn.o_proj",
      "model.language_model.layers.4.self_attn.q_conv1d",
      "model.language_model.layers.4.self_attn.q_proj",
      "model.language_model.layers.4.self_attn.v_conv1d",
      "model.language_model.layers.4.self_attn.v_proj",
      "model.language_model.layers.40.mlp.gate",
      "model.language_model.layers.40.self_attn.b_proj",
      "model.language_model.layers.40.self_attn.f_a_proj",
      "model.language_model.layers.40.self_attn.f_b_proj",
      "model.language_model.layers.40.self_attn.g_a_proj",
      "model.language_model.layers.40.self_attn.g_b_proj",
      "model.language_model.layers.40.self_attn.k_conv1d",
      "model.language_model.layers.40.self_attn.k_proj",
      "model.language_model.layers.40.self_attn.o_proj",
      "model.language_model.layers.40.self_attn.q_conv1d",
      "model.language_model.layers.40.self_attn.q_proj",
      "model.language_model.layers.40.self_attn.v_conv1d",
      "model.language_model.layers.40.self_attn.v_proj",
      "model.language_model.layers.41.mlp.gate",
      "model.language_model.layers.41.self_attn.b_proj",
      "model.language_model.layers.41.self_attn.f_a_proj",
      "model.language_model.layers.41.self_attn.f_b_proj",
      "model.language_model.layers.41.self_attn.g_a_proj",
      "model.language_model.layers.41.self_attn.g_b_proj",
      "model.language_model.layers.41.self_attn.k_conv1d",
      "model.language_model.layers.41.self_attn.k_proj",
      "model.language_model.layers.41.self_attn.o_proj",
      "model.language_model.layers.41.self_attn.q_conv1d",
      "model.language_model.layers.41.self_attn.q_proj",
      "model.language_model.layers.41.self_attn.v_conv1d",
      "model.language_model.layers.41.self_attn.v_proj",
      "model.language_model.layers.42.mlp.gate",
      "model.language_model.layers.42.self_attn.b_proj",
      "model.language_model.layers.42.self_attn.f_a_proj",
      "model.language_model.layers.42.self_attn.f_b_proj",
      "model.language_model.layers.42.self_attn.g_a_proj",
      "model.language_model.layers.42.self_attn.g_b_proj",
      "model.language_model.layers.42.self_attn.k_conv1d",
      "model.language_model.layers.42.self_attn.k_proj",
      "model.language_model.layers.42.self_attn.o_proj",
      "model.language_model.layers.42.self_attn.q_conv1d",
      "model.language_model.layers.42.self_attn.q_proj",
      "model.language_model.layers.42.self_attn.v_conv1d",
      "model.language_model.layers.42.self_attn.v_proj",
      "model.language_model.layers.43.mlp.gate",
      "model.language_model.layers.43.self_attn.indexer.weights_proj",
      "model.language_model.layers.43.self_attn.indexer.wk",
      "model.language_model.layers.43.self_attn.indexer.wq_b",
      "model.language_model.layers.43.self_attn.kv_b_proj",
      "model.language_model.layers.44.mlp.gate",
      "model.language_model.layers.44.self_attn.b_proj",
      "model.language_model.layers.44.self_attn.f_a_proj",
      "model.language_model.layers.44.self_attn.f_b_proj",
      "model.language_model.layers.44.self_attn.g_a_proj",
      "model.language_model.layers.44.self_attn.g_b_proj",
      "model.language_model.layers.44.self_attn.k_conv1d",
      "model.language_model.layers.44.self_attn.k_proj",
      "model.language_model.layers.44.self_attn.o_proj",
      "model.language_model.layers.44.self_attn.q_conv1d",
      "model.language_model.layers.44.self_attn.q_proj",
      "model.language_model.layers.44.self_attn.v_conv1d",
      "model.language_model.layers.44.self_attn.v_proj",
      "model.language_model.layers.45.eh_proj",
      "model.language_model.layers.45.mlp.gate",
      "model.language_model.layers.45.self_attn.indexer.weights_proj",
      "model.language_model.layers.45.self_attn.indexer.wk",
      "model.language_model.layers.45.self_attn.indexer.wq_b",
      "model.language_model.layers.45.self_attn.kv_b_proj",
      "model.language_model.layers.5.mlp.gate",
      "model.language_model.layers.5.self_attn.b_proj",
      "model.language_model.layers.5.self_attn.f_a_proj",
      "model.language_model.layers.5.self_attn.f_b_proj",
      "model.language_model.layers.5.self_attn.g_a_proj",
      "model.language_model.layers.5.self_attn.g_b_proj",
      "model.language_model.layers.5.self_attn.k_conv1d",
      "model.language_model.layers.5.self_attn.k_proj",
      "model.language_model.layers.5.self_attn.o_proj",
      "model.language_model.layers.5.self_attn.q_conv1d",
      "model.language_model.layers.5.self_attn.q_proj",
      "model.language_model.layers.5.self_attn.v_conv1d",
      "model.language_model.layers.5.self_attn.v_proj",
      "model.language_model.layers.6.mlp.gate",
      "model.language_model.layers.6.self_attn.b_proj",
      "model.language_model.layers.6.self_attn.f_a_proj",
      "model.language_model.layers.6.self_attn.f_b_proj",
      "model.language_model.layers.6.self_attn.g_a_proj",
      "model.language_model.layers.6.self_attn.g_b_proj",
      "model.language_model.layers.6.self_attn.k_conv1d",
      "model.language_model.layers.6.self_attn.k_proj",
      "model.language_model.layers.6.self_attn.o_proj",
      "model.language_model.layers.6.self_attn.q_conv1d",
      "model.language_model.layers.6.self_attn.q_proj",
      "model.language_model.layers.6.self_attn.v_conv1d",
      "model.language_model.layers.6.self_attn.v_proj",
      "model.language_model.layers.7.mlp.gate",
      "model.language_model.layers.7.self_attn.indexer.weights_proj",
      "model.language_model.layers.7.self_attn.indexer.wk",
      "model.language_model.layers.7.self_attn.indexer.wq_b",
      "model.language_model.layers.7.self_attn.kv_b_proj",
      "model.language_model.layers.8.mlp.gate",
      "model.language_model.layers.8.self_attn.b_proj",
      "model.language_model.layers.8.self_attn.f_a_proj",
      "model.language_model.layers.8.self_attn.f_b_proj",
      "model.language_model.layers.8.self_attn.g_a_proj",
      "model.language_model.layers.8.self_attn.g_b_proj",
      "model.language_model.layers.8.self_attn.k_conv1d",
      "model.language_model.layers.8.self_attn.k_proj",
      "model.language_model.layers.8.self_attn.o_proj",
      "model.language_model.layers.8.self_attn.q_conv1d",
      "model.language_model.layers.8.self_attn.q_proj",
      "model.language_model.layers.8.self_attn.v_conv1d",
      "model.language_model.layers.8.self_attn.v_proj",
      "model.language_model.layers.9.mlp.gate",
      "model.language_model.layers.9.self_attn.b_proj",
      "model.language_model.layers.9.self_attn.f_a_proj",
      "model.language_model.layers.9.self_attn.f_b_proj",
      "model.language_model.layers.9.self_attn.g_a_proj",
      "model.language_model.layers.9.self_attn.g_b_proj",
      "model.language_model.layers.9.self_attn.k_conv1d",
      "model.language_model.layers.9.self_attn.k_proj",
      "model.language_model.layers.9.self_attn.o_proj",
      "model.language_model.layers.9.self_attn.q_conv1d",
      "model.language_model.layers.9.self_attn.q_proj",
      "model.language_model.layers.9.self_attn.v_conv1d",
      "model.language_model.layers.9.self_attn.v_proj",
      "model.visual.blocks.0.attn.proj",
      "model.visual.blocks.0.attn.qkv",
      "model.visual.blocks.0.mlp.down_proj",
      "model.visual.blocks.0.mlp.gate_proj",
      "model.visual.blocks.0.mlp.up_proj",
      "model.visual.blocks.0.norm1",
      "model.visual.blocks.0.norm2",
      "model.visual.blocks.1.attn.proj",
      "model.visual.blocks.1.attn.qkv",
      "model.visual.blocks.1.mlp.down_proj",
      "model.visual.blocks.1.mlp.gate_proj",
      "model.visual.blocks.1.mlp.up_proj",
      "model.visual.blocks.1.norm1",
      "model.visual.blocks.1.norm2",
      "model.visual.blocks.10.attn.proj",
      "model.visual.blocks.10.attn.qkv",
      "model.visual.blocks.10.mlp.down_proj",
      "model.visual.blocks.10.mlp.gate_proj",
      "model.visual.blocks.10.mlp.up_proj",
      "model.visual.blocks.10.norm1",
      "model.visual.blocks.10.norm2",
      "model.visual.blocks.11.attn.proj",
      "model.visual.blocks.11.attn.qkv",
      "model.visual.blocks.11.mlp.down_proj",
      "model.visual.blocks.11.mlp.gate_proj",
      "model.visual.blocks.11.mlp.up_proj",
      "model.visual.blocks.11.norm1",
      "model.visual.blocks.11.norm2",
      "model.visual.blocks.12.attn.proj",
      "model.visual.blocks.12.attn.qkv",
      "model.visual.blocks.12.mlp.down_proj",
      "model.visual.blocks.12.mlp.gate_proj",
      "model.visual.blocks.12.mlp.up_proj",
      "model.visual.blocks.12.norm1",
      "model.visual.blocks.12.norm2",
      "model.visual.blocks.13.attn.proj",
      "model.visual.blocks.13.attn.qkv",
      "model.visual.blocks.13.mlp.down_proj",
      "model.visual.blocks.13.mlp.gate_proj",
      "model.visual.blocks.13.mlp.up_proj",
      "model.visual.blocks.13.norm1",
      "model.visual.blocks.13.norm2",
      "model.visual.blocks.14.attn.proj",
      "model.visual.blocks.14.attn.qkv",
      "model.visual.blocks.14.mlp.down_proj",
      "model.visual.blocks.14.mlp.gate_proj",
      "model.visual.blocks.14.mlp.up_proj",
      "model.visual.blocks.14.norm1",
      "model.visual.blocks.14.norm2",
      "model.visual.blocks.15.attn.proj",
      "model.visual.blocks.15.attn.qkv",
      "model.visual.blocks.15.mlp.down_proj",
      "model.visual.blocks.15.mlp.gate_proj",
      "model.visual.blocks.15.mlp.up_proj",
      "model.visual.blocks.15.norm1",
      "model.visual.blocks.15.norm2",
      "model.visual.blocks.16.attn.proj",
      "model.visual.blocks.16.attn.qkv",
      "model.visual.blocks.16.mlp.down_proj",
      "model.visual.blocks.16.mlp.gate_proj",
      "model.visual.blocks.16.mlp.up_proj",
      "model.visual.blocks.16.norm1",
      "model.visual.blocks.16.norm2",
      "model.visual.blocks.17.attn.proj",
      "model.visual.blocks.17.attn.qkv",
      "model.visual.blocks.17.mlp.down_proj",
      "model.visual.blocks.17.mlp.gate_proj",
      "model.visual.blocks.17.mlp.up_proj",
      "model.visual.blocks.17.norm1",
      "model.visual.blocks.17.norm2",
      "model.visual.blocks.18.attn.proj",
      "model.visual.blocks.18.attn.qkv",
      "model.visual.blocks.18.mlp.down_proj",
      "model.visual.blocks.18.mlp.gate_proj",
      "model.visual.blocks.18.mlp.up_proj",
      "model.visual.blocks.18.norm1",
      "model.visual.blocks.18.norm2",
      "model.visual.blocks.19.attn.proj",
      "model.visual.blocks.19.attn.qkv",
      "model.visual.blocks.19.mlp.down_proj",
      "model.visual.blocks.19.mlp.gate_proj",
      "model.visual.blocks.19.mlp.up_proj",
      "model.visual.blocks.19.norm1",
      "model.visual.blocks.19.norm2",
      "model.visual.blocks.2.attn.proj",
      "model.visual.blocks.2.attn.qkv",
      "model.visual.blocks.2.mlp.down_proj",
      "model.visual.blocks.2.mlp.gate_proj",
      "model.visual.blocks.2.mlp.up_proj",
      "model.visual.blocks.2.norm1",
      "model.visual.blocks.2.norm2",
      "model.visual.blocks.20.attn.proj",
      "model.visual.blocks.20.attn.qkv",
      "model.visual.blocks.20.mlp.down_proj",
      "model.visual.blocks.20.mlp.gate_proj",
      "model.visual.blocks.20.mlp.up_proj",
      "model.visual.blocks.20.norm1",
      "model.visual.blocks.20.norm2",
      "model.visual.blocks.21.attn.proj",
      "model.visual.blocks.21.attn.qkv",
      "model.visual.blocks.21.mlp.down_proj",
      "model.visual.blocks.21.mlp.gate_proj",
      "model.visual.blocks.21.mlp.up_proj",
      "model.visual.blocks.21.norm1",
      "model.visual.blocks.21.norm2",
      "model.visual.blocks.22.attn.proj",
      "model.visual.blocks.22.attn.qkv",
      "model.visual.blocks.22.mlp.down_proj",
      "model.visual.blocks.22.mlp.gate_proj",
      "model.visual.blocks.22.mlp.up_proj",
      "model.visual.blocks.22.norm1",
      "model.visual.blocks.22.norm2",
      "model.visual.blocks.23.attn.proj",
      "model.visual.blocks.23.attn.qkv",
      "model.visual.blocks.23.mlp.down_proj",
      "model.visual.blocks.23.mlp.gate_proj",
      "model.visual.blocks.23.mlp.up_proj",
      "model.visual.blocks.23.norm1",
      "model.visual.blocks.23.norm2",
      "model.visual.blocks.3.attn.proj",
      "model.visual.blocks.3.attn.qkv",
      "model.visual.blocks.3.mlp.down_proj",
      "model.visual.blocks.3.mlp.gate_proj",
      "model.visual.blocks.3.mlp.up_proj",
      "model.visual.blocks.3.norm1",
      "model.visual.blocks.3.norm2",
      "model.visual.blocks.4.attn.proj",
      "model.visual.blocks.4.attn.qkv",
      "model.visual.blocks.4.mlp.down_proj",
      "model.visual.blocks.4.mlp.gate_proj",
      "model.visual.blocks.4.mlp.up_proj",
      "model.visual.blocks.4.norm1",
      "model.visual.blocks.4.norm2",
      "model.visual.blocks.5.attn.proj",
      "model.visual.blocks.5.attn.qkv",
      "model.visual.blocks.5.mlp.down_proj",
      "model.visual.blocks.5.mlp.gate_proj",
      "model.visual.blocks.5.mlp.up_proj",
      "model.visual.blocks.5.norm1",
      "model.visual.blocks.5.norm2",
      "model.visual.blocks.6.attn.proj",
      "model.visual.blocks.6.attn.qkv",
      "model.visual.blocks.6.mlp.down_proj",
      "model.visual.blocks.6.mlp.gate_proj",
      "model.visual.blocks.6.mlp.up_proj",
      "model.visual.blocks.6.norm1",
      "model.visual.blocks.6.norm2",
      "model.visual.blocks.7.attn.proj",
      "model.visual.blocks.7.attn.qkv",
      "model.visual.blocks.7.mlp.down_proj",
      "model.visual.blocks.7.mlp.gate_proj",
      "model.visual.blocks.7.mlp.up_proj",
      "model.visual.blocks.7.norm1",
      "model.visual.blocks.7.norm2",
      "model.visual.blocks.8.attn.proj",
      "model.visual.blocks.8.attn.qkv",
      "model.visual.blocks.8.mlp.down_proj",
      "model.visual.blocks.8.mlp.gate_proj",
      "model.visual.blocks.8.mlp.up_proj",
      "model.visual.blocks.8.norm1",
      "model.visual.blocks.8.norm2",
      "model.visual.blocks.9.attn.proj",
      "model.visual.blocks.9.attn.qkv",
      "model.visual.blocks.9.mlp.down_proj",
      "model.visual.blocks.9.mlp.gate_proj",
      "model.visual.blocks.9.mlp.up_proj",
      "model.visual.blocks.9.norm1",
      "model.visual.blocks.9.norm2",
      "model.visual.downsample",
      "model.visual.merger.down_proj",
      "model.visual.merger.gate_proj",
      "model.visual.merger.proj",
      "model.visual.merger.up_proj",
      "model.visual.patch_embed.proj"
    ],
    "kv_cache_scheme": null,
    "quant_method": "compressed-tensors",
    "quantization_status": "compressed",
    "sparsity_config": {},
    "transform_config": {},
    "version": "0.13.0"
  },
~~~
62 shards, 72 files, 328697665988 bytes, including 328658647928 tensor payload bytes. Non-shard files and byte sizes from projects/glm/evidence/evidence-initial.tar.gz member manifest.json:
- .gitattributes 2197
- README.md 3522
- chat_template.jinja 10830
- config.json 43222
- configuration.json 29
- generation_config.json 194
- model.safetensors.index.json 8257226
- processor_config.json 909
- tokenizer.json 20217442
- tokenizer_config.json 761
The publisher revision records Update chat_template.jinja. Local post-processing script, qlean_config.json, template/tokenizer replacement, preprocessor_config.json or generation_config.json restoration, bits warning repair, Transformers v5 forget_gate / attn_hc remap, modules_to_not_convert cleanup: NOT FOUND IN WORKSPACE.
## 4. Throughput launch
Exact argument vector from projects/glm/evidence/glm53-flash-zw810-rerun-20261122/sweep-start.log line 8 rendered with shell quoting:
~~~sh
/opt/glm-flash/builds/factory-compat-20261021T152817Z/venv/bin/python -m sglang.launch_server --model-path /root/glm-ppu-validation/model-ram-glm-20261122-143629 --tp-size 8 --context-length 1048576 --host 0.0.0.0 --port 8000 --served-model-name model --trust-remote-code --attention-backend nsa --quantization w8a8_int8 --kv-cache-dtype bfloat16 --reasoning-parser glm45 --tool-call-parser glm47 --dsa-prefill-backend tilelang --dsa-decode-backend tilelang --disable-custom-all-reduce --disable-shared-experts-fusion --weight-loader-disable-mmap --model-loader-extra-config '{"num_threads": 2}' --mem-fraction-static 0.86 --enable-metrics --mamba-radix-cache-strategy extra_buffer_lazy
~~~
Recorded shell lines from [projects/glm/evidence/glm53-flash-zw810-rerun-20261122/profiles-run3.sh](https://github.com/eric15342335/metax-thead-llm-serving/blob/123f5b7096f126271d7955f92fb338673468bf77/projects/glm/evidence/glm53-flash-zw810-rerun-20261122/profiles-run3.sh):
~~~sh
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
  setsid bash -c 'source /usr/local/PPU_SDK/envsetup.sh cuda; export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7; unset NCCL_ALGO; exec python3 -B -u "$0" "$@"' \
    "$base/launch_from_ram.py" "$ram" --port 8000 --enable-metrics "$@" > "$name-start.log" 2>&1 < /dev/null &
lazy_flags=(--mem-fraction-static 0.86 --server-arg=--mamba-radix-cache-strategy --server-arg=extra_buffer_lazy)
start_server sweep "${lazy_flags[@]}"
~~~
Exact cache environment:
~~~json
{
  "SGLANG_JIT_CACHE_DIR": "/opt/glm-flash/experiments/context1m-20261022-r2/caches/warm-cache-0",
  "TILELANG_CACHE_DIR": "/opt/glm-flash/experiments/context1m-20261022-r2/caches/warm-cache-1",
  "TRITON_CACHE_DIR": "/opt/glm-flash/experiments/context1m-20261022-r2/caches/warm-cache-2",
  "DG_JIT_CACHE_DIR": "/opt/glm-flash/experiments/context1m-20261022-r2/caches/warm-cache-3",
  "DG_CACHE_DIR": "/opt/glm-flash/experiments/context1m-20261022-r2/caches/warm-cache-3",
  "SGLANG_DG_CACHE_DIR": "/opt/glm-flash/experiments/context1m-20261022-r2/caches/warm-cache-3"
}
~~~
raw_environment_read_or_saved=false. Further NCCL_*, ACCL_*, SGLANG_SAIL_*, SGLANG_OPT_* and allocator exports for this sweep: NOT FOUND IN WORKSPACE. NCCL_ALGO explicitly unset. No --nsa-* override, --mamba-full-memory-ratio, --cuda-graph-max-bs, --max-running-requests, --disable-piecewise-cuda-graph or --disable-overlap-schedule in actual argv. Resolved state from sweep/server-info.json:
~~~json
{
  "mamba_full_memory_ratio": 0.9,
  "max_running_requests": null,
  "disable_overlap_schedule": false,
  "cuda_graph_config": {
    "decode": {
      "backend": "full",
      "max_bs": 512,
      "bs": [
        1,
        2,
        4,
        8,
        12,
        16,
        24,
        32,
        40,
        48,
        56,
        64,
        72,
        80,
        88,
        96,
        104,
        112,
        120,
        128,
        136,
        144,
        152,
        160,
        168,
        176,
        184,
        192,
        200,
        208,
        216,
        224,
        232,
        240,
        248,
        256,
        272,
        288,
        304,
        320,
        336,
        352,
        368,
        384,
        400,
        416,
        432,
        448,
        464,
        480,
        496,
        512
      ],
      "tc_compiler": "eager",
      "max_context_size": null,
      "full_prefill_max_req": null,
      "full_prefill_prefix_chunk_tokens": null,
      "max_seq_len": null
    },
    "prefill": {
      "backend": "breakable",
      "max_bs": 2048,
      "bs": [
        4,
        8,
        12,
        16,
        20,
        24,
        28,
        32,
        48,
        64,
        80,
        96,
        112,
        128,
        144,
        160,
        176,
        192,
        208,
        224,
        240,
        256,
        288,
        320,
        352,
        384,
        416,
        448,
        480,
        512,
        576,
        640,
        704,
        768,
        832,
        896,
        960,
        1024,
        1280,
        1536,
        1792,
        2048
      ],
      "tc_compiler": "eager",
      "max_context_size": null,
      "full_prefill_max_req": null,
      "full_prefill_prefix_chunk_tokens": null,
      "max_seq_len": null
    }
  },
  "speculative_algorithm": null,
  "version": "0.0.0.dev0"
}
~~~
## 5. Failures, workarounds and replacement-weight risks
Single-card dummy load failed first with ValueError: Model loader extra config is not supported for load format LoadFormat.DUMMY. Retry raised torch.OutOfMemoryError allocating 4.50 GiB with 2.11 GiB free, 93.78 GiB allocated. Both logs are in projects/glm/evidence/evidence-test.tar.gz as single-test-attempt1.log and single-test-attempt2.log. Downloads stopped on shards 1 and 17 (projects/glm/docs/history.md).
PCCL failed with 64 MiB /dev/shm. Remount, socket fallback and namespace tmpfs failed. A private libpccl.so redirected /dev/shm to /root/pc and all eight ranks returned sum 36. Source: projects/glm/docs/launch-command-record.md.
Recorded outcomes from projects/glm/evidence/20261122-zw810/README.md and projects/glm/evidence/glm53-flash-zw810-rerun-20261122/README.md:
All three 32K cold/warm pairs completed. The 95% VRAM guard stopped baseline context testing during the first 128K case at a sampled 93,528 MiB. The run cannot establish a safe numeric-order long-context baseline at static fraction 0.86. Its partial context records and guard logs are in baseline-context.tar. Exact prompt preparation encountered HTTP 503 as the baseline was stopping. Run it again on a healthy server outside timed cases. ICN serving startup has begun from the same RAM keeper.
Across three ICN C256 runs, mean throughput was 2,645.21 output tokens/s, 1.47% below the warm numeric baseline. All 768 requests completed. The ICN context guard stopped the server after a 93,832 MiB sample. Retain numeric order and default PCCL for the next profile. The serving results fall short of the promotion gate. Full ICN evidence is preserved in icn-full.tar.
The frozen launcher accepted FlashMLA sparse for DSA prefill and decode with page size 256. Model loading proceeded, then graph capture failed in the installed KPool tail check. With index_kpool greater than 1, that check allows only FA3, TileLang, and TRTLLM for the affected path. It does not use page size, so changing to 64 would leave the reported failure in place. Keep TileLang and shared-expert fusion disabled. EAGLE 3/1/4 was queued next using the live RAM checkpoint.
The 1,048,576-context EAGLE 3/1/4 launch failed during decode graph capture. The frozen SM80 KPool BF16 adapter rejected max_context_len above 262,208. The RAM keeper survived. Retrying the low-concurrency EAGLE workload with a 262,144 context limit and overlap still enabled. This is a separate short-workload profile and its context limit differs from the original numeric baseline.
Across three 4K-output C1 runs, EAGLE 3/1/4 averaged 38.48 output tokens/s, 16.3% below the original 1M non-speculative baseline. All 48 requests completed. Natural stops totaled 24/48 versus 21/48 on the original baseline. The matched 256K non-speculative control is still pending.
The third 16K-output run finished all four requests naturally at 40.27 output tokens/s. The next C8 workload crashed the overlap-enabled EAGLE 3/1/4 scheduler with a 24-versus-8 tensor shape mismatch. C16 through C256 did not run. The 5/1/6 handoff hit address already in use before initialization. That is a launch failure and does not test that configuration. Both logs and the completed 3/1/4 measurements are in eagle-314-256k-and-516-start.tar. KDA startup proceeded independently.
The extra_buffer_lazy profile allocated the same 1,188 Mamba slots and raised the resolved running-request cap from 237 to 297. The KV pool fell from 2,012,672 to 1,990,912 tokens. Three matched C256 runs will measure how much of the higher cap translates into throughput.
All three KDA C256 runs completed. Throughput was 2,749.24, 2,809.51, and 2,819.68 output tokens/s. The three-run mean was 2,792.81. The last two averaged 2,814.60, 4.84% above the warm numeric baseline. All 671 sampled TP0 retraction readings were zero. Promote `extra_buffer_lazy` for C256 throughput under the revised 3% minimum.
The 0.82 static fraction with 160 Mamba slots, prefill graphs disabled, and 8,192-token chunks initialized with 3,367,680 KV tokens and cap 32. Exact chat inputs calibrated to 999,392, 1,048,000, and 1,032,192 tokens. The guard stopped the run at 94,562 MiB before exact capacity was verified. The matched 256K control finished. Both runs are archived in control-and-context.tar.gz. A 0.79 static fraction and 4,096-token chunk retry is queued behind EAGLE 5/1/6 with overlap off.
The matched 256K non-speculative control completed its C1 and C8–C256 workloads. The EAGLE 5/1/6 fallback with overlap disabled completed the first 4K- and 16K-output C1 cases at 24.82 and 24.24 output tokens/s. Its second C1 replicate was interrupted at wrap-up. No EAGLE configuration cleared promotion, and an end-to-end crossover is still unmeasured.
The first step, 262,144 tokens, crossed the 95% guard. Per-PPU memory sat at 79.6–80.4 GB for the first 30 s of prefill. It then rose to 82.9 GB at 50 s, 89.8 GB at 61 s and 93.9 GB at 66 s (`trace`). At 93,868 MiB, above 93,389, the guard sent SIGTERM to the server. The request still finished: first text at 127.5 s, all three planted records returned, 166 output tokens. The ramp stopped there.
The same flags at 0.75 static gave a KV pool of 2,754,304 tokens (server info). Per-PPU memory started lower, at 75.7–76.4 GB, but reached 92.0 GB 23 s into prefill and 94.4 GB at 25 s, so the guard stopped the server at 94,394 MiB (`trace`). SGLang logged the SIGTERM and drained the request: first text at 66.4 s, all three records returned, 368 output tokens, no out-of-memory error in `ctx075-start.log`.
Every request stopped naturally, the server stayed healthy after each one, and the server log has no out-of-memory error or traceback. Peak memory hardly moved between 256K and 1,048,000 tokens (96,060 to 96,124 MiB, 97.8% of 98,304), which confirms that ppu-smi shows memory the allocator has reserved, not memory the request needs. A 95% threshold on that number is not a crash signal for this server, so the earlier guard stops at 0.75, 0.79 and 0.82 were false alarms. KV pool 3,104,768 tokens. Data in `ctx079-unguarded/`.
3. **Packages:** `server-packages.sh` stopped on 7 proposed upgrades (systemd, udev, libcap2 and their libraries). It reran with `ALLOW_DEPENDENCY_UPGRADES=1`. Before and after versions are in `logs/apt-20261122-143911/`. No PPU SDK package changed.
   - The first lazy launch failed with "Address already in use" because port 8000 was still in TIME_WAIT (`lazy-start-port-busy.log`, `profiles-attempt1.log`). The image launcher binds without `SO_REUSEADDR`, so the driver now waits until the port has no sockets.
CUTLASS packed-INT8 NaN/Inf, dropped DSA scale, DeepGEMM autotune timeout, torchcodec/visual.* failure, glm45/glm47 crash or demonstrated enable_thinking / reasoning_effort bug in the measured sweep: NOT FOUND IN WORKSPACE. The launch log records reasoning_config=ReasoningToggleConfig(toggle_param=None, default_enabled=None, special_case='always', effort_kwarg=None).
The local FP8 profile projects/deepseek/server/models/orca-glm-5.3-flash-fp8.env pins eric310/GLM-5.3-Flash-FP8 at 8e0bec98011f8a6bc86a67f0be3c7ea1c6582b3b. Proof of identity with orcarouter/GLM-5.3-Flash-Uncensored-FP8, identical config, 12,479 edited matrices or correct FP8 scale decoding and calibrated accuracy after conversion: NOT FOUND IN WORKSPACE. The frozen launcher binds a specific model contract. Its acceptance and the publisher scores apply to the T-HEAD weights.
## 6. Benchmark client and accuracy
Verbatim benchmark lines from [projects/glm/evidence/glm53-flash-zw810-rerun-20261122/profiles-run3.sh](https://github.com/eric15342335/metax-thead-llm-serving/blob/123f5b7096f126271d7955f92fb338673468bf77/projects/glm/evidence/glm53-flash-zw810-rerun-20261122/profiles-run3.sh):
~~~sh
  python3 -B "$repo/lib/serving_sweep.py" --dataset "$data" --output "$result" --concurrency "$level" --max-output-tokens "$cap" --effort max || { log "FAILED $result"; return 1; }
  run_case "sweep/sweep-c$level.jsonl" "$level" 4096 "sweep/c$level" || true
~~~
The sweep expands 16 real prompts from projects/deepseek/benchmarks/real_queries_20261027.jsonl. C256 warmup, case-specific prefixes, flush per case, effort max, 4096 output cap. Raw sources are sweep/c<C>/c<C>-summary.json under the rerun directory. Completion tokens include reasoning.

|Clients|Completed|Natural|Capped|Prompt tokens|Output tokens|Output tok/s|Input + output tok/s|
|---:|---:|---:|---:|---:|---:|---:|---:|
|1|16|6|10|1221|54237|46.2890890776806|47.3311632662207|
|2|16|5|11|1221|54303|82.294008285695|84.1443845838154|
|4|16|5|11|1221|53334|149.592327260472|153.01701379411|
|8|16|6|10|1221|52820|241.018840090772|246.590290370038|
|16|16|7|9|1221|53553|430.426721220056|440.240382949739|
|32|32|11|21|2442|103980|725.042538075475|742.07036917742|
|64|64|24|40|4884|212871|1145.58114164128|1171.86475141329|
|128|128|49|79|9768|421317|1897.52327050127|1941.51629073605|
|256|256|91|165|19566|844348|3020.85041747526|3090.85231156196|

Local text smoke returned 1加1等于2。 in 0.893 s. The long-context rerun recovered 3/3 planted records at each tested prompt size through 1048000. Paired local BF16/FP8 vs INT8 scores, tool-calling accuracy, reasoning-format score and vision accuracy: NOT FOUND IN WORKSPACE. The publisher names the comparator GLM-5.3-Flash without specifying precision. The following scores and commands are quoted from its model card.
The model was evaluated on IFEval GSM8K C-EVAL benchmarks. 

### Accuracy

<table>
  <tr>
   <td><strong>Benchmark</strong>
   </td>
   <td><strong>GLM-5.3-Flash</strong>
   </td>
   <td><strong>GLM-5.3-Flash-Quant-W-INT8-PerChannel-A-INT8-PerToken (this model)</strong>
   </td>
   <td><strong>Recovery</strong>
   </td>
  </tr>
  <tr>
   <td>GSM8K
   </td>
   <td>97.42
   </td>
   <td>97.4
   </td>
   <td>99.97%
   </td>
  </tr>
  <tr>
   <td>IFEval
   </td>
   <td>90.57
   </td>
   <td>90
   </td>
   <td>99.37%
   </td>
  </tr>
  <tr>
   <td>C-EVAL
   </td>
   <td>94.21
   </td>
   <td>94.3
   </td>
   <td>100.09%
   </td>
  </tr>
</table>

### Reproduction

The IFEval GSM8K C-EVAL results were obtained using the `EvalScope` and `SGLang` framework.

Install T-head SGLang `(Version: 0.5.18)` and EvalScope `(Version: 1.5.1)` in container first.

#### Launching server
```
MODEL_PATH=<Path to GLM-5.3-Flash-Quant-W-INT8-PerChannel-A-INT8-PerToken>
SGLANG_USE_MODELSCOPE=true python3 -m sglang.launch_server --model-path $MODEL_PATH \
  --tp-size 8 --attention-backend nsa --mem-fraction-static 0.75 --speculative-algorithm EAGLE \
  --speculative-num-steps 5 --speculative-eagle-topk 1 --speculative-num-draft-tokens 6 \
  --quantization w8a8_int8 --trust-remote-code --kv-cache-dtype bfloat16 \
  --max-running-requests 64 --disable-overlap-schedule --dist-timeout 24000 --watchdog-timeout 24000 \
  --served-model-name GLM-5.3-Flash --reasoning-parser glm45 --tool-call-parser glm47 \
  --dsa-prefill-backend flashmla_sparse --dsa-decode-backend flashmla_sparse \
  --disable-custom-all-reduce --disable-shared-experts-fusion --nsa-decode-backend flashmla_sparse \
  --cuda-graph-max-bs 32 --disable-piecewise-cuda-graph
```

#### Evaluating model in a new terminal
```
evalscope eval \
  --model GLM-5.3-Flash --api-url http://127.0.0.1:8000/v1  --api-key EMPTY \
  --eval-type openai_api --datasets ceval \
  --dataset-args '{"ceval": {"few_shot_num": 0, "filters": {"remove_until": "</think>"}}}' \
  --eval-batch-size 128 \
  --generation-config '{"max_tokens": 32768, "temperature": 1, "top_p": 0.95, "n": 1}' \
  --timeout 60000 --stream --work-dir outputs
```

# License
Copyright (c) 2026, T-Head (Shanghai) Semiconductor Co., Ltd.
The KDA and DSA exclusions have checkpoint evidence. Their attribution to qlean and a ZW810 speed or accuracy comparison of 0.5.17 against 0.5.21: NOT FOUND IN WORKSPACE. MTP was disabled throughout the measured sweep. EAGLE 3/1/4 crashed at C8. Completed EAGLE C256 comparison: NOT FOUND IN WORKSPACE.
