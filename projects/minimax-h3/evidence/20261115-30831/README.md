# MiniMax H3 C550 test

Status: stopped at the user's request. No H3 inference ran.

The installer exited with status 128 during the upstream vLLM Git transfer (`early EOF`). The separate vendor dependency download was stopped. Partial downloads, logs and the ready RAM checkpoint remain preserved. The existing DeepSeek service was not stopped or changed.

The previous H3 host on port 32063 closes its SSH connection. The reachable host on port 30831 has four MetaX C550 64 GiB GPUs, MACA 3.8.2.6 and KMD 3.8.30. Its existing DeepSeek service remains running during isolated runtime preparation.

The existing FL2VA checkpoint in the user's authorized shared-store folder was staged recursively into `/root/minimax-h3/model-ram`. The RAM stager reported READY; keeper PID 1023102 remains responsible for that copy. No checkpoint hashes or file comparisons were performed.

The runtime installer reuses the project's existing isolated build and SDK repacker. It honors `JOBS=64` for this host's 77-core CPU quota. The pinned Omni adapter is `35cc3687bba127a760331bea9466bf554dce028b`; the vLLM, MetaX and Omni components target the 0.26 release line. Existing evidence records the user's authorization for Python 3.10, the adapter's Python metadata override, the maca_private TVM/TileLang pins and stock mcoplib 0.4.13.

Planned acceptance: operator and collective checks, then TP4 text-to-video with native audio, 1024×576, 24 fps, four seconds, 20 denoising steps and seed 1101. Verify both media tracks and decode with FFmpeg. Startup, generation time and resource use will be recorded when inference runs.

Sources: [MetaX H3 tests](https://github.com/MetaX-MACA/vllm-omni-metax/tree/main/tests/minimax_h3), [MetaX installation](https://github.com/MetaX-MACA/vllm-omni-metax/blob/main/docs/getting_started/installation.md), [official checkpoint](https://huggingface.co/MiniMaxAI/MiniMax-H3).

The local strict quality gate passed for the existing `preflight.py`: Ruff, formatting, Pylint, strict mypy, pyscn and workspace duplicate check. The changed shell installer passed remote Bash syntax checking.
