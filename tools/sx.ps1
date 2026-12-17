<#
.SYNOPSIS
Short wrapper for SSH, dsctl, and Git Bash commands using server.env.

.EXAMPLE
.\tools\sx.ps1 -p <ssh-port> "hostname; free -h"
.\tools\sx.ps1 -p <ssh-port> -d "status"
.\tools\sx.ps1 -b "serve/c550/bootstrap.sh"
#>
[CmdletBinding(DefaultParameterSetName = 'Ssh')]
param(
    [Parameter(ParameterSetName = 'Ssh')]
    [Parameter(ParameterSetName = 'Dsctl')]
    [int]$p = $(if ($env:PORT) { [int]$env:PORT } else { 0 }),

    [Parameter(ParameterSetName = 'Dsctl', Mandatory)]
    [switch]$d,

    [Parameter(ParameterSetName = 'Bash', Mandatory)]
    [switch]$b,

    [Parameter(Position = 0, Mandatory, ValueFromRemainingArguments)]
    [string[]]$Cmd
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$envFile = Join-Path $root 'server.env'
if (-not (Test-Path $envFile)) {
    throw "Missing $envFile (copy server.env.example to server.env)"
}

$bash = 'C:\Program Files\Git\bin\bash.exe'
# Bash sources server.env here too, so both paths read the same values.
$cfg = @{}
foreach ($name in @('SERVER')) {
    $cfg[$name] = & $bash -c 'set -a; . "$1"; printf "%s" "${!2}"' _ ($envFile -replace '\\', '/') $name
}

$joined = ($Cmd -join ' ').Trim()

if ($b) {
    & $bash -c "set -a; source '$($envFile -replace '\\', '/')'; set +a; $joined"
    exit $LASTEXITCODE
}

if ($p -le 0) { throw "Specify -p <ssh-port> or set `$env:PORT" }
$server = $cfg['SERVER']
if (-not $server) { throw "SERVER is not set in $envFile" }

if ($d) {
    $joined = "/root/deepseek-w8a8/dsctl.sh $joined"
}

$ssh = 'C:\Windows\System32\OpenSSH\ssh.exe'
& $ssh -T -p $p -o BatchMode=yes -o ClearAllForwardings=yes -o ConnectTimeout=10 $server $joined
exit $LASTEXITCODE
