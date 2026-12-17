#Requires -Version 7.3
param([string[]]$Files)
$ErrorActionPreference = 'Stop'
# A native command that exits non-zero stops the script.
$PSNativeCommandUseErrorActionPreference = $true
$workspacePath = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$toolPath = Join-Path $workspacePath '.venv-benchmark-checks/Scripts'
$env:PYTHONDONTWRITEBYTECODE = '1'
# Shared code in lib/ is importable by every checked file (pylint uses PYTHONPATH, mypy MYPYPATH).
$libPath = Join-Path $workspacePath 'lib'
$env:PYTHONPATH = (@($libPath, $env:PYTHONPATH) | Where-Object { $_ }) -join [IO.Path]::PathSeparator
$env:MYPYPATH = $libPath
$configPath = Join-Path $PSScriptRoot 'pyproject.toml'
if (-not $Files) { $Files = @(
    Get-ChildItem -Recurse -File -Filter *.py (Join-Path $workspacePath 'lib'), (Join-Path $workspacePath 'serve') |
        ForEach-Object FullName
) }
& "$toolPath/ruff.exe" check --no-cache --config $configPath @files
& "$toolPath/ruff.exe" format --no-cache --check --config $configPath @files
& "$toolPath/pylint.exe" --persistent=n @files
& "$toolPath/mypy.exe" --cache-dir "$workspacePath/.cache/quality/mypy" --config-file $configPath @files
& "$toolPath/pyscn.exe" check @files
# Every call also checks the whole workspace for copied code; see duplicates.py.
& "$toolPath/python.exe" -B (Join-Path $PSScriptRoot 'duplicates.py')
# Layout and link checks, in report-only mode until the reorganization's last phase.
$allowPath = Join-Path $PSScriptRoot 'layout-allowlist.txt'
& "$toolPath/python.exe" -B (Join-Path $PSScriptRoot 'layout.py') $workspacePath --allowlist $allowPath --report
Push-Location $workspacePath
try { & "$toolPath/python.exe" -B (Join-Path $PSScriptRoot 'linkcheck.py') --allowlist $allowPath --report }
finally { Pop-Location }



