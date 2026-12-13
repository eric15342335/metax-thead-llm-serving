param([string[]]$Files)
$ErrorActionPreference = 'Stop'
$workspacePath = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$toolPath = Join-Path $workspacePath '.venv-benchmark-checks/Scripts'
$env:PYTHONDONTWRITEBYTECODE = '1'
# Shared code in lib/ is importable by every checked file (pylint uses PYTHONPATH, mypy MYPYPATH).
$libPath = Join-Path $workspacePath 'lib'
$env:PYTHONPATH = (@($libPath, $env:PYTHONPATH) | Where-Object { $_ }) -join [IO.Path]::PathSeparator
$env:MYPYPATH = $libPath
$configPath = Join-Path $PSScriptRoot 'pyproject.toml'
$sourcePath = Join-Path $workspacePath 'projects/deepseek/benchmarks'
$runBenchmarkTests = -not $Files
if (-not $Files) { $Files = @(
    (Join-Path $sourcePath 'benchmark_suite_20261027.py'),
    (Join-Path $sourcePath 'test_benchmark_suite_20261027.py')
) }
& "$toolPath/ruff.exe" check --no-cache --config $configPath @files
if ($LASTEXITCODE -ne 0) { throw 'Ruff failed' }
& "$toolPath/ruff.exe" format --no-cache --check --config $configPath @files
if ($LASTEXITCODE -ne 0) { throw 'Ruff format failed' }
& "$toolPath/pylint.exe" --persistent=n @files
if ($LASTEXITCODE -ne 0) { throw 'Pylint failed' }
& "$toolPath/mypy.exe" --cache-dir "$workspacePath/.cache/quality/mypy" --config-file $configPath @files
if ($LASTEXITCODE -ne 0) { throw 'mypy failed' }
& "$toolPath/pyscn.exe" check @files
if ($LASTEXITCODE -ne 0) { throw 'pyscn failed' }
if ($runBenchmarkTests) {
    & "$toolPath/python.exe" -m unittest discover -s $sourcePath -p test_benchmark_suite_20261027.py
    if ($LASTEXITCODE -ne 0) { throw 'Unit tests failed' }
}
# Every call also checks the whole workspace for copied code; see duplicates.py.
& "$toolPath/python.exe" -B (Join-Path $PSScriptRoot 'duplicates.py')
if ($LASTEXITCODE -ne 0) { throw 'Duplicate check failed' }
# Layout and link checks, in report-only mode until the reorganization's last phase.
$allowPath = Join-Path $PSScriptRoot 'layout-allowlist.txt'
& "$toolPath/python.exe" -B (Join-Path $PSScriptRoot 'layout.py') $workspacePath --allowlist $allowPath --report
if ($LASTEXITCODE -ne 0) { throw 'Layout check failed' }
Push-Location $workspacePath
try { & "$toolPath/python.exe" -B (Join-Path $PSScriptRoot 'linkcheck.py') --allowlist $allowPath --report }
finally { Pop-Location }
if ($LASTEXITCODE -ne 0) { throw 'Link check failed' }



