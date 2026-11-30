
## 25 October 2026 — primary-agent W8A8 preflight
User authorized primary agent to resume W8A8 compatibility testing in existing container, with no new subagents. This supersedes deployment-stop only for this new W8A8 trial; mixed FP4/FP8 remains stopped.

Exact SSH command succeeded. Installed select_int8_moe_backend was called with 256 experts, six experts/token, hidden 4096, intermediate 2048, BF16 input, SILU, DeepseekV4 routing, TP1 synthetic selector configuration. Default quant keys: static per-channel symmetric INT8 weights; dynamic per-token symmetric INT8 activation. It raised NotImplementedError: No Int8 MoE backend supports the deployment configuration. No backend forced or predicate bypassed. This is a failed configuration gate, not proof every TP8/configuration combination fails. Actual 0731 metadata dimensions/format were not reverified in this trial.

Stopped at this first compatibility failure per user's rule. No GPU kernel run, dependencies installed, weights downloaded, image/runtime modified, or checkpoint-format compatibility established. Remote evidence: /root/w8a8-preflight/selector-result.json. Only personal cache directories and this result were created under /root; environment variables were scoped to interactive shell. Local HF metadata browser request unavailable; no alternate retrieval attempted. Await user authorization for any diagnostic next step (e.g. one reason-only backend-predicate inspection).

## 25 Oct — authorized corrected W8A8 trial stopped during harness inspection
Existing SSH session connected. Successfully imported installed MetaX INT8 oracle and MetaX TritonExperts, and inspected make_int8_moe_quant_config signature. My inspection then requested TritonExperts.supports_quant_scheme, but installed class exposes _supports_quant_scheme instead. Python raised AttributeError. This is my harness/introspection error, NOT an INT8 compatibility rejection. Per stop-on-failure rule no further remote command/test attempted. Vendor selector and tiny GPU execution remain untested; no install or weights download.
Next proposed action requires user authorization: correct that one attribute lookup and continue the originally requested selector/kernel test.

## Authoritative W8A8 test result — 25 October 2026
User authorized correcting routine harness mistakes without asking and continuing the same bounded test. Corrected MetaX W8A8 selector PASS; real tiny GPU kernel PASS; numerical validation PASS.

Normal vllm.plugins.load_general_plugins() initializes the vendor patches/OOT registration, and init_workspace_manager(cuda:0) initializes the normal runtime allocator. The standalone harness initially omitted these startup steps; their exceptions were harness defects, not compatibility failures. No support predicate bypass or site-package edit was used.

- Model-like selector: 256 experts, top 6, H4096, I2048, BF16, TP1; TRITON / vendor TritonExperts.
- Executed GPU0 test: E8, H128, I128, M4, top 6; signed INT8 weights, per-channel scales and dynamic per-token activation quantization.
- Output[4, 128], all finite. Relative RMS error 0.01363430079 (1.36343%) against FP32 dequantized-weight reference; declared limit 5%. Max absolute error 0.0004742746241. Reference does not include activation rounding, so tolerance includes quantization error.
- No full model, TP8 communication, model-size kernel, checkpoint loader integration, or model quality claim. No model weights downloaded, packages installed, image replaced, or environment modified persistently. Test/cache/results remain under /root. Existing shell received root-only cache env variables.
- Local script: deployment/preflight_w8a8_metax.py. Exact result and sanitized log copied locally into deployment/research/w8a8-2026-10-25/vendor-result.json and vendor-run.log.
- W8A8 remains a viable existing-image candidate after this kernel gate. MixedFP4/FP8 deployment remains stopped.
