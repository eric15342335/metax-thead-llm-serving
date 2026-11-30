# GLM-5.3-Flash W8A8 with EAGLE on 4x PPU-ZW810 (T6), 27 November 2026

SSH 32236, SGLang 0.5.21, TP4. Remote folder `/root/glm-ppu-spec/`.

**Result: no benchmark.** CUDA-graph capture fails, and eager benchmarks are not useful, so nothing was measured. The open item is number 9 in `task_plan.md`.

| Attempt | Log | Outcome |
| --- | --- | --- |
| 1 | `logs/sglang-spec-attempt1-oom.log` | Rank 2 scheduler killed during initialization (exit code -9, SGLang suggests the host OOM killer) |
| 2 | `logs/sglang-spec-attempt2-prefill-graph-assert.log` | tilelang `AssertionError: warp_row_tiles must be greater than 16, got 8` in prefill CUDA-graph capture |
| 3, 4 | `logs/sglang-spec-attempt3-bad-arg.log`, `logs/sglang-spec-attempt4-bad-arg.log` | Launch script argument error (a literal `\n` written by the edit) |
| 5 | `logs/sglang-spec.log` | With `--disable-prefill-cuda-graph`: the same assertion, now in decode CUDA-graph capture |

The scripts used:
- `launch-spec.sh` is the attempt 5 launch. It sets `SGLANG_JIT_DEEPGEMM_PRECOMPILE=0`, which skips the roughly 145-hour DeepGEMM precompile, and passes `--disable-prefill-cuda-graph`.
- `launch-spec-attempt2.sh` is the attempt 2 launch.
- `t6-fix.py`, `t6-fix.sh` and `t6-relaunch.sh` are the edits and the relaunch between attempts.

`logs/stage-glm53.log` is the RAM staging log. `logs/wait_health.out` is the health poll. `results/` is empty. All 12 files match the remote copies by SHA-256, and the log hashes are in `../../raw-files.sha256`.
