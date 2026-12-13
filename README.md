# Fudan model experiments

Inference experiments on MetaX C550 and T-Head PPU-ZW810 GPUs: serving recipes, benchmarks, and runtime preparation for DeepSeek V4 Flash, GLM-5.3-Flash, Qwen3.8, MiniMax H3, and EmbeddingGemma 2.

- Deploy GLM-5.3-Flash on a C550 server: [docs/runbooks/deploy-glm.md](docs/runbooks/deploy-glm.md) (one command, `serve/c550/deploy.sh`).
- Results: [results/README.md](results/README.md), one folder per run with its `run.yaml`, generated from `results/index.json`.
- Docs: [docs/](docs/) covers models, hardware, runbooks, dated reports, and history. Old paths are in [docs/path-map.tsv](docs/path-map.tsv).
- Rules for agents: [AGENTS.md](AGENTS.md).

## Current runs

Runs with status `current` in `results/index.json`:

| Run | Model | GPU | Engine | Kind |
| --- | --- | --- | --- | --- |
| [20261213-c550-glm-5.3-flash-dflash2-agentic](results/20261213-c550-glm-5.3-flash-dflash2-agentic/README.md) | glm-5.3-flash | 8 x c550 | sglang 0.5.21 | benchmark |
| [20261213-c550-glm-5.3-flash-dflash2-b1-64-082](results/20261213-c550-glm-5.3-flash-dflash2-b1-64-082/README.md) | glm-5.3-flash | 8 x c550 | sglang 0.5.21 | benchmark |
| [20261213-c550-glm-5.3-flash-dflash2-coding](results/20261213-c550-glm-5.3-flash-dflash2-coding/README.md) | glm-5.3-flash | 8 x c550 | sglang 0.5.21 | benchmark |
| [20261213-c550-glm-5.3-flash-dspark-g8-agentic](results/20261213-c550-glm-5.3-flash-dspark-g8-agentic/README.md) | glm-5.3-flash | 8 x c550 | sglang 0.5.21 | benchmark |
| [20261213-c550-glm-5.3-flash-dspark-g8-b1-64-0.78](results/20261213-c550-glm-5.3-flash-dspark-g8-b1-64-0.78/README.md) | glm-5.3-flash | 8 x c550 | sglang 0.5.21 | benchmark |
| [20261213-c550-glm-5.3-flash-dspark-g8-coding](results/20261213-c550-glm-5.3-flash-dspark-g8-coding/README.md) | glm-5.3-flash | 8 x c550 | sglang 0.5.21 | benchmark |
| [20261213-c550-glm-5.3-flash-l3-anomaly](results/20261213-c550-glm-5.3-flash-l3-anomaly/README.md) | glm-5.3-flash | 8 x c550 | sglang 0.5.21 | diagnosis |
| [20261213-c550-glm-5.3-flash-mtp-agentic](results/20261213-c550-glm-5.3-flash-mtp-agentic/README.md) | glm-5.3-flash | 8 x c550 | sglang 0.5.21 | benchmark |
| [20261213-c550-glm-5.3-flash-mtp-b1-64](results/20261213-c550-glm-5.3-flash-mtp-b1-64/README.md) | glm-5.3-flash | 8 x c550 | sglang 0.5.21 | benchmark |
| [20261213-c550-glm-5.3-flash-mtp-coding](results/20261213-c550-glm-5.3-flash-mtp-coding/README.md) | glm-5.3-flash | 8 x c550 | sglang 0.5.21 | benchmark |
| [20261213-c550-glm-5.3-flash-nospec-agentic](results/20261213-c550-glm-5.3-flash-nospec-agentic/README.md) | glm-5.3-flash | 8 x c550 | sglang 0.5.21 | benchmark |
| [20261213-c550-glm-5.3-flash-nospec-b1-64](results/20261213-c550-glm-5.3-flash-nospec-b1-64/README.md) | glm-5.3-flash | 8 x c550 | sglang 0.5.21 | benchmark |
| [20261213-c550-glm-5.3-flash-nospec-coding](results/20261213-c550-glm-5.3-flash-nospec-coding/README.md) | glm-5.3-flash | 8 x c550 | sglang 0.5.21 | benchmark |
| [20261213-c550-glm-5.3-flash-spec-compare-4way](results/20261213-c550-glm-5.3-flash-spec-compare-4way/README.md) | glm-5.3-flash | 8 x c550 | sglang 0.5.21 | comparison |
| [20261213-c550-glm-5.3-flash-traffic-agentic-4way](results/20261213-c550-glm-5.3-flash-traffic-agentic-4way/README.md) | glm-5.3-flash | 8 x c550 | sglang 0.5.21 | comparison |
| [20261213-c550-glm-5.3-flash-traffic-coding-4way](results/20261213-c550-glm-5.3-flash-traffic-coding-4way/README.md) | glm-5.3-flash | 8 x c550 | sglang 0.5.21 | comparison |

## Layout

| Folder | Contents |
| --- | --- |
| [serve/](serve/c550/README.md) | Serving tools per GPU: the C550 controller `dsctl.sh`, its profiles, bootstrap, and deploy; the PPU-ZW810 runbook in [serve/ppu-zw810/](serve/ppu-zw810/README.md) |
| [lib/](lib/README.md) | Shared code used by every model: copy helper, RAM copier, benchmark tools, and request-log archiver |
| [tools/](tools/quality/README.md) | Quality, layout, and link checks; the results normalizer; the EvalScope runner; the checkpoint converter |
| [results/](results/README.md) | Benchmark and diagnosis runs |
| [docs/](docs/) | Model pages, hardware pages, runbooks, reports, and history |

Server addresses and storage folders are not in the code. Copy `server.env.example` to `server.env` (git-ignored) and fill it in; the tools read it on the PC, and the bootstraps copy it to the server.

`.gitignore` excludes credentials, tool environments, caches, image archives, source tarballs, and raw benchmark records (per-request JSONL, Prometheus snapshots, telemetry, logs, and `raw/` folders). Those raw records stay on disk beside their reports. `.gitattributes` stores every file byte for byte so evidence files and LF shell scripts stay intact.

## License

Code is licensed under the Apache License 2.0 ([LICENSE](LICENSE)); documentation and benchmark results are under CC BY 4.0 ([LICENSE-docs](LICENSE-docs)).
