# Historical findings and progress

Historical evidence only; see project README for current state.

## findings.md

Prior instance used PC SSH transport through SOCKS 1080 and remote proxy10808; the 10809 proxy routed verified ModelScope/CDN directly. These are historical observations, not confirmed for new instance. Online research found hardware-specific W8A8 formats; must identify image runtime and expected checkpoint first.

Remote: PPU-ZW810 96 GiB, driver 1.5.3, torch 2.11.0. CUDA device discovery and 32x32 matmul passed. ModelScope direct API HTTP 200; loopback 10808 available, 10809 absent; proxy variables unset. Exact image receipt repo T-HEAD/GLM-5.3-Flash-Quant-W-INT8-PerChannel-A-INT8-PerToken revision 9f7ff65febc8bb3f423972561030366e0a6e8dfa, 328697665988 bytes. Saved launcher asserts 8 devices; do not bypass without authorization. Vendor source https://github.com/t-head/sglang-for-sail commit e62cdd0084212b7cb535b7de645fc985df9c3dca. Upstream roadmap https://github.com/sgl-project/sglang/issues/37519 documents SAIL CUDA-compatible torch device and vendor W8A8 backend. Ascend W8A8 and Sunrise FlagOS recipes are distinct formats, unsuitable substitutes without validation.

Model card fetched from pinned ModelScope API and SHA256 verified: static per-channel INT8 weights, dynamic per-token INT8 activations; SGLang w8a8_int8/TP8. Exact model card references SGLang 0.5.18. Official server args https://docs.sglang.io/docs/advanced_features/server_arguments defines dummy load-format as random weights for profiling. Vendor roadmap describes SAIL integration as in progress; no claim that generic upstream NVIDIA/Ascend instructions validate this image. Saved prepare-only returned 0. Single PPU basic matmul returned 32.0. Full model not validated.

## progress.md

2026-10-26: Read routing handoff and previous deployment pause record. New SSH host key accepted into workspace known_hosts_glm_ppu. Authentication pending.

Started root-confined four-worker resumable downloader PID6885; pinned 72 files 328697665988 bytes. Verified README/config SHA256 and actual direct CDN 1 MiB HTTP 206 range. No delete calls. Saved launcher prepare-only executing with MODEL_PATH under /root, output redirected to prepare.log. Entrypoint hard-codes TP8 and asserts 8 devices; do not falsely label basic torch or OOM as complete inference verification.

User authorized separate single-PPU harness. Prepared dummy-weight allocation test using saved runtime/environment, TP1/context 4096/eager/loopback, caches/tmp under /root. This test cannot validate actual checkpoint loading. Download metadata separately prioritized; full four-worker download continues. Early aggregate speed 2.6 MiB/s ~33 h extrapolation, not completion guarantee.

Dummy test attempt 1 reached model-loader selection and failed because DummyModelLoader rejects model-loader-extra-config. Routine harness correction removed this incompatible option; old harness/log preserved, attempt 2 started. No runtime/environment workaround applied.

Attempt 2 reached Glm5NextModel -> Glm5NextMoE -> W8A8Int8MoEMethod.create_weights -> torch.empty and raised torch.OutOfMemoryError requesting 4.50 GiB with 2.11 GiB free, 93.78 GiB allocated. This is a dummy allocation test, not a completed checkpoint load. GPU processes exited; ppu-smi empty afterward. Download 1.253 GB/328.698 GB (0.381%), 3.15 MiB/s cumulative, ~27.5 h extrapolated remaining. Download PID6885 continues. Root-confined pipeline PID14911 waits for downloader exit and requires download-complete.json (all SHA256 verified) before one actual safetensors TP1 test; logs real-test.log and result real-test-result.json. No automatic server restart or 8 GPU launch. Initial evidence local backup SHA256 04801515c08d3954f7655e3067902577299c11f901f03cb5184e4f574fe12995.

Test evidence backup transferred locally; SHA256 1ab937aa54c83aac09ae24957a8aacda5187df22cc14e37983a2c0b4c74eeff96 matches remote. Archive listing verified. Full download and actual-checkpoint test remain pending in background.

2026-10-26 follow-up inspection after user-reported shutdown: SSH reachable; /root artifacts preserved. 7,863,959,405 / 328,697,665,988 bytes present (2.39246%). 11 files size-complete including shard 5 (SHA verified in download.log); shards 1-4 partial (538966726, 648035014, 634976967, 643955398 bytes). 57 files missing. Partial last-write 2026-10-26 00:35:49 Hong Kong. Downloader exited with Integrity failure for incomplete shard 1; no download/test processes. No completion marker; real-test.log says DOWNLOAD_INCOMPLETE_NO_INFERENCE. Inspection only; no restart or file changes on remote.

User authorized download restart. Resumed existing downloader without altering files via nohup PID2307, log /root/glm-ppu-validation/download-resume-20261026T135022Z.log. Starting bytes 7863959405. No inference pipeline restarted.

2026-10-27: User authorized restart after shard 17 integrity failure; preserved all files. Started nohup downloader PID681052 with log /root/glm-ppu-validation/download-resume-20261027T050921Z.log, baseline 109058124738 bytes. Existing completed shards reverified on startup.

