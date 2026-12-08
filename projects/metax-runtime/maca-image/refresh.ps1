<#
.SYNOPSIS
Refresh a MetaX MACA image and write an upload tarball.

.DESCRIPTION
Builds Dockerfile in this folder over -BaseImage, verifies that no MetaX-compiled
package moved, then saves the result. The tarball is written to a temporary name and
moved over -OutputTar only after the save succeeds, so a failed run never leaves a
half-written upload file.

Nothing existing is removed: the base image, its tag and any running container are
left alone, and the previous image stays reachable under its own tag.

.EXAMPLE
./refresh.ps1 -BaseImage sglang_0.5.19-maca...:sglang -Tag sglang_0.5.21-maca...:sglang `
    -SglangBranch release/v0.5.21 -OutputTar D:/images/sglang-0.5.21.tar

.EXAMPLE
# An image that is not SGLang: updates, pip upgrades and nvtop only.
./refresh.ps1 -BaseImage vllm-metax_0.30.0-maca...:vllm -Tag vllm-metax-refreshed:vllm `
    -SglangBranch '' -OutputTar D:/images/vllm-metax-refreshed.tar
#>
param(
    [Parameter(Mandatory = $true)][string]$BaseImage,
    [Parameter(Mandatory = $true)][string]$Tag,
    [string]$OutputTar,
    [string]$BaseTar,
    [string]$SglangBranch = 'release/v0.5.21',
    [string]$Source = 'sglang',
    [string]$NvtopCommit = '71094a9f7dfbfe7cbe9faebfdf055e580a034283',
    [switch]$NoVerify
)

$ErrorActionPreference = 'Stop'
$contextPath = $PSScriptRoot
$runtimePath = Split-Path $contextPath -Parent
$logPath = Join-Path $runtimePath 'logs'
New-Item -ItemType Directory -Force -Path $logPath | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$scriptPath = Join-Path $contextPath 'safe_upgrade.py'

function Invoke-Step {
    param([string]$Name, [scriptblock]$Body)
    Write-Host "==> $Name" -ForegroundColor Cyan
    & $Body
    if ($LASTEXITCODE -ne 0) { throw "$Name failed (exit $LASTEXITCODE)" }
}

# Read the pinned packages out of an image as name -> version, for the
# before/after check. The reason text is dropped: only a version move matters here.
function Get-PinnedPackages {
    param([string]$Image)
    $output = Get-Content -Raw $scriptPath |
        docker run -i --rm --entrypoint /opt/conda/bin/python $Image - classify 2>$null
    $versions = @{}
    foreach ($line in ($output -split "`n")) {
        if ($line -match '^\s+PIN\s+(\S+)==(\S+)') { $versions[$Matches[1]] = $Matches[2] }
    }
    return $versions
}

# The package this build replaces on purpose is not a vendor package to preserve.
function Compare-PinnedPackages {
    param([hashtable]$Before, [hashtable]$After, [string]$Replaced)
    $problems = @()
    foreach ($name in $Before.Keys) {
        if ($name -ieq $Replaced) { continue }
        if (-not $After.ContainsKey($name)) {
            $problems += "$name $($Before[$name]) is gone"
        }
        elseif ($After[$name] -ne $Before[$name]) {
            $problems += "$name $($Before[$name]) -> $($After[$name])"
        }
    }
    return $problems
}

docker image inspect $BaseImage *> $null
if ($LASTEXITCODE -ne 0) {
    if (-not $BaseTar) { throw "Base image $BaseImage is not loaded and -BaseTar was not given." }
    Invoke-Step "Load $BaseTar" { docker load -i $BaseTar }
    docker image inspect $BaseImage *> $null
    if ($LASTEXITCODE -ne 0) {
        throw "Loaded $BaseTar but $BaseImage is still absent; check the tag inside the tarball."
    }
}

$before = if ($NoVerify) { @{} } else { Get-PinnedPackages $BaseImage }

$buildLog = Join-Path $logPath "build-$stamp.log"
Invoke-Step "Build $Tag (log: $buildLog)" {
    docker build --progress=plain --provenance=false `
        --build-arg BASE_IMAGE=$BaseImage `
        --build-arg SGLANG_BRANCH=$SglangBranch `
        --build-arg NVTOP_COMMIT=$NvtopCommit `
        -t $Tag $contextPath 2>&1 | Tee-Object -FilePath $buildLog
}

if (-not $NoVerify) {
    Invoke-Step 'Verify nvtop' { docker run --rm --entrypoint /usr/local/bin/nvtop $Tag --version }
    # Not a plain `pip check`: a pinned vendor wheel the branch has outgrown, such as
    # sglang-kernel, reports a conflict that cannot be fixed without a CUDA build.
    Invoke-Step 'Verify dependencies against the pins' {
        docker run --rm --entrypoint /opt/conda/bin/python $Tag /sgl-workspace/safe_upgrade.py verify
    }

    $after = Get-PinnedPackages $Tag
    $moved = Compare-PinnedPackages -Before $before -After $after -Replaced $Source
    if ($moved) {
        $moved | ForEach-Object { Write-Host "  $_" }
        throw 'A MetaX-compiled package changed version. The image was built but is NOT saved.'
    }
    $kept = $before.Count - 1
    Write-Host "Verified: $kept pinned packages unchanged." -ForegroundColor Green
}

if (-not $OutputTar) {
    Write-Host "Built $Tag. No -OutputTar given, so nothing was saved." -ForegroundColor Yellow
    return
}

$temporaryTar = Join-Path (Split-Path $OutputTar -Parent) ".tmp-$(Split-Path $OutputTar -Leaf)"
# --platform keeps the archive to one manifest, matching the vendor tarballs. Without it
# the tarball also carries BuildKit's attestation manifest, on platform unknown/unknown.
# The panel parses that shape too, so this is tidiness, not a fix for a failed import.
Invoke-Step "Save $Tag" { docker save --platform linux/amd64 -o $temporaryTar $Tag }
Move-Item -LiteralPath $temporaryTar -Destination $OutputTar -Force
$size = (Get-Item -LiteralPath $OutputTar).Length
Write-Host "Wrote $OutputTar ($size bytes)." -ForegroundColor Green
