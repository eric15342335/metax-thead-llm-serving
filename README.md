# Fudan model experiments

Inference experiments on MetaX C550 and T-Head PPU-ZW810 GPUs: serving recipes, benchmarks and MetaX runtime preparation.

**To run the DeepSeek server, follow [serve/c550/README.md](serve/c550/README.md).**

| Location | Contents |
| --- | --- |
| [DeepSeek](docs/models/deepseek-v4-flash.md) | W8A8/W4A8 server runbook, control script with model profiles, new-server bootstrap, [four-C550 W4A8 report](results/20261115-c550-deepseek-v4-flash-0731-w4a8/README.md), benchmark tools, raw results, deployment history, [throughput tuning and batch-1 research](docs/reports/20261113-deepseek-v4-flash-batch1-optimization.md) |
| [GLM](docs/models/glm-5.3-flash.md) | One-command RAM-first PPU inference launcher, APT setup, download tools and evidence; GLM-5.3-Flash on 8 C550 GPUs runs through the DeepSeek controller (profile, benchmarks and acceptance linked there) |
| [Qwen3.8](docs/models/qwen3.8-flash-next.md) | Qwen3.8-Flash-Next W8A8 with images and tools on 4 PPUs: launch script, the flags that make images and answers work, smoke test, benchmarks |
| [MiniMax-H3](docs/models/minimax-h3.md) | Four-C550 deployment in progress: APT pins recorded, isolated Python 3.10 runtime build running |
| [C550 microbenchmarks](results/20261024-c550-host-microbenchmarks/benchmarks.md) | GEMM, memory, copy and collective benchmarks of the C550 host, and the scripts that ran them |
| [MetaX runtime](projects/metax-runtime/README.md) | [Image refresh tool](projects/metax-runtime/maca-image/README.md): rebuilds any MetaX image with Ubuntu and Python updates, a MetaX nvtop and optionally an SGLang branch, never replacing a vendor-compiled wheel. Also the superseded MACA 3.9.1 / vLLM 0.32 image route (local archives, never GPU-tested), build logs, source audit, upgrade notes, and the native GLM-5.3 runtime installer for the C550 instances |
| [Shared tools](lib/README.md) | One copy of the code every model uses: copy helper, RAM copier, benchmark collector, long-context prompts. Downloads use the official `ms-hub` CLI |
| [Quality checks](tools/quality/README.md) | Ruff, Pylint, mypy and pyscn gate for changed Python |
| [AGENTS.md](AGENTS.md) | Rules for AI agents working here |
| docs/ | [MetaX nvtop build](docs/nvtop-metax.md), [restoring SSH on an Ubuntu 24.04 instance](docs/ssh-ubuntu24.md) |

Server addresses and storage folders are not in the code: copy `server.env.example` to `server.env` (git-ignored) and fill it in. The tools read it on the PC, and the bootstraps copy it to the server.

`.gitignore` keeps out credentials, tool environments and caches, the MetaX image archives and source tarballs, and material kept only on the owner's PC (working notes, network and hardware audits, the persona dataset engine). It also excludes raw benchmark records (per-request JSONL, Prometheus snapshots, telemetry, profiler traces, generated prompts, and a few large evidence tarballs, 266 MB on 13 November). Those stay on disk beside their reports, while reports and summary files are tracked. `.gitattributes` stores every file byte for byte, so evidence files and LF shell scripts stay intact.

Dated documents describe their observation dates.

## License

Code is licensed under the Apache License 2.0 ([LICENSE](LICENSE)); documentation and benchmark results are under CC BY 4.0 ([LICENSE-docs](LICENSE-docs)).
