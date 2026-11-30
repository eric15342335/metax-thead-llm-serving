# Shared tools

Code that works for every model and server lives here, one copy each. Project folders call it from here and never keep their own copy (rule in the root `AGENTS.md`; `tools/quality/check.ps1` fails on copies).

| File | What it does | Used by |
| --- | --- | --- |
| `xfer.sh` | Copy a file or folder between the PC and a server; resumes broken copies and checks each copy's size and modification time | Both bootstraps; run it directly too |
| `ram_stage.py` | Copy a checkpoint into sealed RAM files (memfd) without integrity verification and keep them alive; optional `--recursive` preserves nested model partitions | DeepSeek `dsctl.sh`, GLM `glmctl.sh`, MiniMax-H3 |
| `server-packages.sh` | Install missing admin, debugging, FFmpeg, htop/btop and nvtop build packages on Ubuntu 22.04/24.04; prevents removals and protected MACA/MetaX/mx/KMD changes, stops on proposed dependency upgrades unless explicitly authorized, and optionally records exact before/after versions under APT_EVIDENCE_DIR. Points Jammy and Noble sources at APT_MIRROR (Huawei Cloud by default) while preserving the original source file | Both bootstraps, before anything else on the server |
| `serving_sweep.py` | Streaming benchmark collector; reads the model name from the server. Kept beside `vllm bench serve` (which the DeepSeek suite uses) because that tool counts reasoning text as the first token and does not time the start of the answer, and because it also runs against GLM's SGLang server without vLLM there | DeepSeek and GLM sweeps, `validate_four_long.py` |
| `prepare_context_cases.py` | Long-context retrieval prompts, measured with the server's tokenizer | DeepSeek and GLM sweeps |
| `bench_matrix.py` | Runs one benchmark: a short-prompt concurrency sweep plus a prompt length x concurrency matrix via `serving_sweep.py` and `prepare_context_cases.py`. Writes `manifest.json` with the arguments, model, server version, and the tools' git commit (`null` on a server, where the tools are copied without git). Copy it next to those two on the server | DeepSeek 13 November benchmark |
| `live_probe.sh` | Read-only snapshot of a serving host under live traffic: two vLLM `/metrics` scrapes plus cgroup CPU, memory, IO and pressure, network counters and a PPU sample every few seconds, then `top`, `ps`, `vmstat` and one nvtop frame. No official tool combines these; `vllm bench serve` generates its own load instead of observing real traffic | Qwen3.8 live probe, 19 November |
| `plot_bench.py` | Markdown tables and seaborn charts (PNG and SVG) from `bench_matrix.py` folders; runs on the PC in `.venv-benchmark-checks`, whose pinned packages are in `tools/quality/pyproject.toml`. Each chart's footnotes define its metrics: total output is SGLang's `output_throughput`, and per-request decode is 1 ÷ median TPOT, a workspace figure. When an input folder holds a saved SGLang `server-info.json` or `server_info.json`, its `max_running_requests` marks that run's levels above it with an asterisk, a footnote about queueing and a note on the decode panel naming the highest level's clients and the running limit. `--name` leads each title. `--series LABEL`, once per input folder, overlays the folders as labelled lines on one concurrency chart; the header keeps only what the runs share, and each run keeps its own cap. `--ylim COLUMN=LOW,HIGH` (`output_tps`, `decode_tps` or `ttft_p50`, repeatable) fixes a panel's y range so separately plotted runs share scales. Axes say "Concurrent clients" and name log scales; a client count missing at a prompt length is marked "no result" in its color | Same |

On a server these files are copied flat into one folder, so they import each other by plain module name. Locally, put `lib/` on the import path. The quality gate does this itself.

`bench_matrix.py` falls back from `/version` to SGLang's `/get_server_info` for version metadata. `plot_bench.py` accepts `--utc-offset-hours` for display timestamps, preserves absent metrics as unknown, and reads SGLang request-retraction counters once at TP0/PP0. It also accepts historical manifests containing a failed version probe. Folders without `manifest.json` (from `glm-bench.sh`, with `ctx<N>-c<C>` stage folders, or from `bench/tput/sweep.sh`) need `--environment` and the `--short-max-output` / `--context-max-output` caps. `--layout story` draws each chart as one 1440 × 2560 PNG with the two panels stacked, its text kept out of the top 14% and 6% side margins that Meta's Instagram Stories ad spec reserves (https://www.facebook.com/business/ads-guide/update/image/instagram-story). The spec's 35% bottom margin is for an ad's call-to-action, so organic Stories keep only 15% for the reply bar. Story panels get about six round y ticks (log axes keep decade ticks), horizontal gridlines only, labels drawn over the line, a 14 pt header and only each footnote's first sentence. `--font-dir DIR` registers the .otf/.ttf files in DIR and puts their family first; the workspace copy of Source Sans 3 is `.cache/fonts/source-sans-3.052R/otf`.

Offline checks, from the workspace root; they write only under `.cache/quality/`:

```bash
bash lib/test_xfer.sh
```

```powershell
$env:PYTHONPATH = (Resolve-Path lib).Path
.venv-benchmark-checks/Scripts/python.exe -m unittest discover -s lib -p "test_*.py"
```

Add a file here only when it has no model- or server-specific settings; settings go in arguments or a profile. Model-specific code stays in `projects/<model>/`. Before writing a tool, check for an official one: ModelScope downloads use `ms-hub` (package `modelscope-hub`, run by `dsctl.sh download`); the workspace downloader that did this until 29 October is in git history.

`projects/metax-runtime/install-glm-runtime.sh` installs the GLM-5.3 vLLM runtime. It runs the official steps of Foretoken's `deploy/inference-engines/vllm-metax/install.sh` (pinned revision) with Foretoken's own patches and `sdk_audio.py`, but is a separate script because that installer deletes its source archives, cannot pin mcoplib, re-downloads everything on each run, needs the MetaX package index and `codeload.github.com` (both blocked from the 13 November C550 instance), and records no manifest. It is model-specific, so it lives in the project folder, not here.
