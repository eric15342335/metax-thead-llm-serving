# Local Python quality gate

Run it before executing any changed custom Python tool (rule in the root `AGENTS.md`). From the workspace root:

```powershell
./tools/quality/check.ps1
```

Without arguments it checks the Python files in `lib/` and `serve/`. To check other files, pass them explicitly; then run their unit tests yourself:

```powershell
./tools/quality/check.ps1 -Files lib/serving_sweep.py, lib/test_serving_sweep.py
$env:PYTHONPATH = (Resolve-Path lib).Path
.venv-benchmark-checks/Scripts/python.exe -m unittest discover -s lib -p 'test_*.py'
```

The gate puts `lib/` on `PYTHONPATH` and `MYPYPATH`, so checked files can import the shared tools. Unit tests need the same `PYTHONPATH`, as above.

Checks: Ruff (E, F, I, B, UP; I covers import sorting), Ruff format, Pylint defaults, strict mypy targeting Python 3.10, and default pyscn. The gate uses the retained `.venv-benchmark-checks` environment with Ruff 0.17.2, Pylint 4.1.3, mypy 2.4.0 and pyscn 1.33.0. `requirements.lock.txt` and `uv.lock` record the dependencies. The environment also holds the packages that `tools/convert/hf_to_ms_w8a8.py` imports (PyTorch for CPU, compressed-tensors, ms2hf, safetensors and psutil), so that mypy and Pylint check that script against the real libraries. The mypy cache is written to `.cache/quality/mypy` and can be deleted at any time.

The gate certifies only the files it checks. It does not cover historical experiment scripts or vendor packages.

A checked file that imports a package this environment does not hold, because it runs only on a GPU host, marks that import line and nothing wider: `# type: ignore[import-not-found]  # pylint: disable=import-error`. The rest of the file is still checked. Current cases: `sglang` in `lib/shared_ram_hicache.py` and `llmcompressor` in `serve/c550/diffusiongemma/quantize_w8a8.py` (whose `AutoProcessor.from_pretrained` call also carries `# type: ignore[no-untyped-call]`, because `transformers` is untyped there).

Every call, with or without `-Files`, also runs `duplicates.py` over the whole workspace. It fails when two code files (`.py`, `.sh`, `.ps1`, `.env`) are byte-identical, or when pyscn finds near-identical Python code (similarity 0.8 or more) in two different files.

- **Scope:** files git would track. Folders named `results`, `remote-results`, `evidence`, `remote-evidence` or `research` are skipped, as is `docs/`. Copies there are records of what ran.
- **Known duplicates:** `known-duplicates.txt` listed the 5 pairs that existed on 29 October 2026; all were merged the same day, so it is empty. If a line is ever there, remove it once its pair is fixed; the check prints a note when a listed pair is gone. Never add new lines: reuse the existing code instead.
- **Tests:** `.venv-benchmark-checks/Scripts/python.exe -m unittest discover -s tools/quality -p test_duplicates.py`
- Shell scripts are only checked for exact copies, not near-copies.

To recreate the environment with uv from the workspace root:

```powershell
$env:UV_CACHE_DIR = Join-Path (Get-Location) '.uv-cache'
uv venv --python 3.13 .venv-benchmark-checks
uv pip sync --python .venv-benchmark-checks/Scripts/python.exe tools/quality/requirements.lock.txt
```
