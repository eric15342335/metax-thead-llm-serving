# Run a benchmark and publish it

## Run it

`lib/bench_matrix.py` runs one benchmark against one server: a short-prompt concurrency sweep, and optionally a prompt length x concurrency matrix. It needs `serving_sweep.py` and `prepare_context_cases.py` beside it, plus a long text for the long prompts (`lib/rfc9293.txt`). Copy the four files to the server with `lib/xfer.sh push`, then on the server:

```bash
python bench_matrix.py --output /root/deepseek-w8a8/results/<run> \
    --short-levels 1,2,4,8,16,32,64 \
    --context-source rfc9293.txt --context-targets 32000 --context-levels 1,2,4 --context-requests 4
```

It writes only under `--output`, which must not exist yet: `manifest.json` (arguments, model, server version), `short/c<N>-summary.json` per level, and the raw per-request records and metrics snapshots. Save the server's settings beside it as `server-info.json` (SGLang's `/get_server_info`).

## Publish it

1. Pull the folder with `lib/xfer.sh pull` into `results/<YYYYMMDD>-<gpu>-<model>-<slug>/`: run date, `c550` or `ppu-zw810`, the model's canonical name (`glm-5.3-flash`, `deepseek-v4-flash`, `qwen3.8-flash-next`, `qwen3.8-27b`, `minimax-h3`, `embeddinggemma-2`), and a short slug. `.gitignore` excludes raw records (`*-requests.jsonl`, `*.prom`, logs, `raw/`); the summaries and manifest are tracked. A folder already on this computer is copied in instead of pulled.
2. Write `run.yaml` (schema: `tools/quality/run.schema.json`). Required fields: `title`, `date`, `gpu` (`name`, `cards`), `model`, `engine` (`name`, `version`), `kind`, `status`, `source` (`tool`, optional `arguments` and `tool_commit`). Add a `series` entry per `manifest.json` (`label`, `format: bench_matrix`, `file`). Any value may be `unknown`. Copy an existing run's `run.yaml` as a starting point.
3. Write a short `README.md` covering what ran, on what, and what it showed.
4. Generate charts and tables: `.venv-benchmark-checks/Scripts/python.exe lib/plot_bench.py results/<run> --output results/<run>` (pass multiple folders and `--series` labels for a comparison; at most eight lines per chart).
5. Regenerate the index: `python tools/results/index.py`, which writes `results/index.json`, `index.csv`, and `README.md`, and refreshes the root `README.md`'s current-runs table.
6. Run the checks. They read `git ls-files`, so stage the new folder first with `git add -N results/<run>`. Then: `python tools/quality/layout.py . --allowlist tools/quality/layout-allowlist.txt` and `python tools/quality/linkcheck.py --allowlist tools/quality/layout-allowlist.txt`.
7. Check the site page: the site builds every run's page from `results/*/run.yaml`, so no site code changes; `cd site && bun run build` shows the new page.
8. Commit the run folder and the three index files in one commit.
