# DeepSeek V4 Flash on MetaX C550

Recipes: [C550](../../serve/c550/README.md), [PPU-ZW810](../../serve/ppu-zw810/README.md).

## Run the server

Follow **[server/README.md](../../serve/c550/README.md)**. It covers SSH, `./dsctl.sh start`, `test` and `stop`, the RAM copy, settings and troubleshooting, plus setting up a new server, copying files, downloading a model and adding another model. No AI agent needed. The SSH port changes whenever the instance restarts.

## PPU W8A8 deployment, 15 November 2026

SSH port 31949 serves DeepSeek V4 Flash 0731 W8A8 on four PPU-ZW810 96 GiB devices, using installed SGLang 0.5.17, TP4, FP8 KV, full decode graphs and a 224-request running cap. Peak output is 3,687 tok/s; the full warmed repeat reaches 3,685. The audited 68-case suite covers 7,875 requests, concurrency through 384, and context through 998,863 tokens. Selected-profile larger-budget retrieval passes 41/41; all 48 real-query requests finish naturally. Cold-compilation effects are labeled separately from warmed results. The service and RAM keeper remain live. Use the [PPU report, updated plots and startup command](../../results/20261115-ppu-zw810-deepseek-v4-flash-0731-vllm/README.md) for this hardware.

## Current W4A8 deployment — 15 November 2026

DeepSeek V4 Flash 0731 W4A8 serves on four C550 64 GiB GPUs at SSH port 30831, using the stock MetaX vLLM 0.28 runtime and the live RAM checkpoint. Use `MODEL=deepseek-v4-flash-0731-w4a8 bash /root/deepseek-w8a8/dsctl.sh start` and `test`. The arithmetic smoke passed. The profile keeps a 1M context limit, BF16 KV, 256 sequences and 0.85 memory utilization.

The full performance suite completed through 384 clients and 1M context: peak 3,160 generated tok/s, single-client 58.9 tok/s, no preemptions. All 80 uncapped general-prompt responses finished, but dedicated single-client 32K retrieval scored 0/4. The user stopped further tests after diagnosis and an uncapped request; retrieval acceptance remains failed. The API remains healthy. See the [W4A8 report and evidence](../../results/20261115-c550-deepseek-v4-flash-0731-w4a8/README.md). Ubuntu packages were fully upgraded at the user's request, and C550-enabled nvtop 3.3.2 detects all four devices.

## W8A8 deployment — 30 October 2026

- DeepSeek V4 Flash 0731 W8A8 is running on the instance at SSH port 32627 with MetaX vLLM 0.28.0 / MACA 3.8.2.6. `MODEL=deepseek-v4-flash-0731-w8a8 ./dsctl.sh test` returned `258` and `PASS`; the service is configured for a 1,048,576-token limit and `MAX_NUM_SEQS=504`.
- The checkpoint is loaded from its authorized tenant folder into RAM, held by keeper PID 7993, then served on loopback port 8000. It remains in RAM after vLLM stops; an instance restart loses the RAM copy. Use the 0731 profile for this deployment.
- The same instance now has `htop`, `btop`, and MetaX-enabled `nvtop` 3.3.2. Ubuntu packages were upgraded with `apt-get full-upgrade --no-remove` (67 upgraded, none removed). Runtime startup and the smoke request passed after the upgrade.

## Previous preview deployment — 29 October 2026

- Model: the preview checkpoint `metax-tech/DeepSeek-V4-Flash-FlexSMQ-AWQ-W8A8` (not the 0731 release), TP8 on MetaX vLLM 0.28.0. 38 files, 297,384,453,705 bytes, in the authorized tenant folder `$MODEL_STORE/deepseek-v4-flash-preview-w8a8`.
- **Last observed stopped:** 28 October, 14:53 HKT. No API listener on port 8000 or workers remained. RAM keeper 9107 was alive then. This 29 October documentation check did not contact the server. Revalidate RAM before loading the model; restage it after an instance restart.
- **Current launch:** context 1,048,576; 504 sequences; batch tokens 4096; memory budget 0.85; graph decode. DeepSeek V4 tokenizer, reasoning and tool parsers are enabled, with automatic tool choice. Startup reports 1,766,776 KV-cache tokens total (1.68 requests at max context); the sequence limit does not imply long-context KV capacity.
- Speed with short questions and low reasoning effort: about 56 tok/s for one client, 674.6 tok/s total for 32 clients with `MAX_NUM_SEQS=32`.
- Latest 0731 high-concurrency sweep: 3,008 generated tok/s at 448 short requests; 504 reached 2,561 tok/s. [Run data and startup search](../../projects/deepseek/results/20261030-0731-maxseq504/README.md).
- **Results:** [serving report](../reports/20261027-deepseek-v4-flash-comprehensive-serving.md) and [raw evidence index](../../results/20261027-c550-deepseek-v4-flash-comprehensive/README.md). All 18 completed cases (420 requests) are saved, plus six responses from the interrupted case. The index links the case checks, SHA-256 inventory and all-pairs MetaXLink topology capture.

## Known problems

- **Several long prompts at once give wrong answers.** Four copies of one 32K prompt sent together: all 6 finished answers wrong. The same prompt alone: correct. Cause unknown. Send long prompts one at a time, or start with `MAX_NUM_SEQS=1`.
- One ~1M prompt gave an empty answer. The 32K, 131K and 262K synthetic tests passed. The later change to a 1,048,576-token default does not resolve the failure.
- `MAX_NUM_SEQS` must be 1, 2, 4 or a multiple of 8. Other values miss a CUDA graph size and decode about 7 times slower.
- The native mixed FP4/FP8 (MXFP4) backend does not start on the C550.
- **DSpark & V4.1 runtime audit (27 November 2026, `[INSPECTED]` / `[EXTERNAL-SOURCE]`):** `vLLM 0.28.0` hits `mask_hidden` on V1 because `vllm_metax/platform.py:1035` forces `VLLM_USE_V2_MODEL_RUNNER=False` (no V1 fix). `sglang_0.5.19` (`512ddff883`) is DSpark-ready in source; `vllm-metax_0.30.0` (`fa7ea7`) still lacks PR #344 and Issue #350; DeepSeek-V4.1-Flash is broken stock on C550 (`xcore1002`, Issues #357/#351/#353). Full tarball pins, KMD `3.8.30` fallback order, and matched benchmark controls: [projects/metax-runtime/tarball-audit.md](../reports/20261127-c550-runtime-tarball-audit.md).

## Folders

| Folder | Contents |
| --- | --- |
| [server/](../../serve/c550/) | Current tools: `dsctl.sh` and its `models/*.env` profiles, the runbook, and `bootstrap.sh` (new server), with offline tests. The RAM copier and copy helper they use are in the shared [lib/](../../lib/README.md); downloads use the official `ms-hub` CLI |
| [benchmarks/](../../results/20261027-c550-deepseek-v4-flash-comprehensive/tools/) | Benchmark tools and their tests: `benchmark_suite_20261027.py`, `validate_four_long.py` (uses the shared collector and context preparer in [lib/](../../lib/README.md)), the suite controller and queue scripts, the query set and `calculate_context_capacity.ps1` |
| [docs/reports/](../reports/) | Reports: [GLM-5.3-Flash v3 SGLang serving summary](../reports/20261209-glm-5.3-flash-v3-sglang-serving.md), the serving report, the [optimization ledger](../reports/20261027-deepseek-v4-flash-throughput-optimization.md) (historical), [context capacity](../reports/20261027-deepseek-v4-flash-context-capacity.md), the [batch-1 roofline and profiling plan](../reports/20261114-deepseek-v4-flash-batch1-roofline.md), the C550 reduced-model investigation, the initial research report and dated [storage observations](../reports/20261027-c550-storage-inspection.md) |
| [results/](../../projects/deepseek/results/) | Raw evidence. `comprehensive-20261027/`: the 27–28 October serving suite. `remote-logs-20261028/`: copy of the server's `logs/` folder. `2026-10-27/`: the first official benchmark (9 cases, 52 requests, one request at a time). Other files: graph, RAM and batching experiments of 27 October |
| [deployment/](../../projects/deepseek/deployment/) | History only: download and preflight tools, model manifests, old launch scripts (`serve_*.sh` point to paths that no longer exist), startup evidence such as [tp8-inference-success-20261027.md](../../projects/deepseek/deployment/tp8-inference-success-20261027.md). Do not use these to start the server. |
| [research](../reports/20261026-deepseek-v4-flash-c550-feasibility/) | `c550-2026-10-26/`: reduced random-weight experiments. They do not show full-checkpoint compatibility. |

Before running changed Python from `server/` or `benchmarks/`, run the [quality gate](../../tools/quality/README.md). Open work: task plan.
