# MXFP4 emulation review

Updated 2026-10-25 (Hong Kong). Local source and package inspection only; no remote state was verified in this turn.

## Findings

- Upstream vLLM v0.28.0 `OCP_MXQuantizationEmulationTritonExperts.is_supported_config` first checks `has_quark()` and then delegates to `TritonExperts.is_supported_config`. `TritonExperts` accepts CUDA-alike platforms. The prior process-local guard bypass therefore established only selector eligibility on the small synthetic C550 config; it did not execute a kernel.
- The emulation `apply()` path dequantizes the packed expert weights before invoking `TritonExperts.apply`. Its registered `dequant_mxfp4` operation imports `quark.torch.kernel.mx` and calls `mx.dq_mxfp4`; the normal vLLM path therefore needs AMD Quark at runtime.
- I fetched the official AMD Quark 0.11.2 universal wheel for inspection only: `amd_quark-0.11.2-py3-none-any.whl`. PyPI metadata gives SHA-256 `33f35793e0a26ae426a89be643f6f0ab25d2ec7a2ea3446c68bbebc2b38c68d3`, wheel size 1,907,249 bytes, and Python range `>=3.9,<3.13` (compatible with the instance's Python 3.10).
- The inspected wheel's MX package contains a Triton dequant implementation, but `quark.torch.kernel.mx.__init__` imports its HIP implementation unconditionally. That HIP module imports `quark.torch.kernel.hw_emulation.extensions`; this module attempts to compile a C++/GPU extension at import time. The wheel contains source files for that extension and no `.so`, `.pyd`, or `.dll`. Setting `QUARK_MXFP4_IMPL=triton` alone does not avoid that import-time compile. No package was installed and no compile was attempted.
- These facts do not show that AMD Quark's Triton dequant or vLLM's TritonExperts can execute correctly on MetaX C550. No MXFP4 operator, numerical reference comparison, model load, or generation was run.

## Connection status

- Native Windows OpenSSH exists and `ssh.exe -V` works. The local configured ProxyCommand names `C:/Program Files/Git/mingw64/bin/connect.exe`; that exact path is absent. The SSH attempt failed before authentication with `CreateProcessW failed error:2` / `posix_spawnp: No such file or directory`. Local TCP port 1080 was listening, but no SSH connection was established, so remote state remains unverified.
- Per parent relaying the user's latest instruction, no further SSH recovery, dependency workarounds, probes, installs, or model downloads were attempted.

## Primary sources

- vLLM v0.28.0 emulation implementation: https://github.com/vllm-project/vllm/blob/v0.28.0/vllm/model_executor/layers/fused_moe/experts/ocp_mx_emulation_moe.py
- vLLM v0.28.0 Triton MoE implementation: https://github.com/vllm-project/vllm/blob/v0.28.0/vllm/model_executor/layers/fused_moe/experts/triton_moe.py
- vLLM v0.28.0 MXFP4 utilities: https://github.com/vllm-project/vllm/blob/v0.28.0/vllm/model_executor/layers/quantization/utils/mxfp4_utils.py
- Official AMD Quark 0.11.2 PyPI metadata: https://pypi.org/pypi/amd-quark/0.11.2/json
- Inspected wheel URL: https://files.pythonhosted.org/packages/95/59/9191965320615f58d582eb805661484f741dac97d6e10c7989f051a6aa7e/amd_quark-0.11.2-py3-none-any.whl
