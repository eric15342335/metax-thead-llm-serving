<#
.SYNOPSIS
Start the local-only C550 fleet control plane.

.EXAMPLE
.\tools\panel\launch.ps1
.\tools\panel\launch.ps1 -Port 8787 -NoOpen
.\tools\panel\launch.ps1 -Rebuild
#>
[CmdletBinding()]
param(
    [ValidateRange(1, 65535)]
    [int]$Port = 8787,

    [switch]$NoOpen,

    [switch]$Rebuild
)

$ErrorActionPreference = 'Stop'
$workspace = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$webDir = Join-Path $PSScriptRoot 'web'
$distIndex = Join-Path $webDir 'dist\index.html'

if ($Rebuild -or -not (Test-Path $distIndex)) {
    if (-not (Test-Path (Join-Path $webDir 'package.json'))) {
        throw "Frontend package.json not found at $webDir"
    }
    $bunCmd = Get-Command bun -ErrorAction SilentlyContinue
    if (-not $bunCmd) {
        $bunCmd = Get-Command bun.exe -ErrorAction SilentlyContinue
    }
    if (-not $bunCmd) {
        throw 'Bun is required to build the control plane UI. Install Bun and retry.'
    }
    $bun = $bunCmd.Source
    Push-Location $webDir
    try {
        if (Test-Path (Join-Path $webDir 'bun.lock')) {
            & $bun install --frozen-lockfile
        } else {
            & $bun install
        }
        if ($LASTEXITCODE -ne 0) {
            exit $LASTEXITCODE
        }
        & $bun run build
        if ($LASTEXITCODE -ne 0) {
            exit $LASTEXITCODE
        }
    } finally {
        Pop-Location
    }
}

# Prefer system python (stdlib-only server): the uv venv launcher in .venv-benchmark-checks
# fails to authenticate to the Windows OpenSSH named-pipe agent (Permission denied).
$sysPython = Get-Command python -ErrorAction SilentlyContinue
$venvPython = Join-Path $workspace '.venv-benchmark-checks\Scripts\python.exe'
$python = if ($sysPython) { $sysPython.Source } elseif (Test-Path $venvPython) { $venvPython } else { 'python' }
$serverScript = Join-Path $PSScriptRoot 'server.py'

$argsList = @($serverScript, '--port', "$Port")
if ($NoOpen) { $argsList += '--no-open' }

& $python @argsList
exit $LASTEXITCODE
