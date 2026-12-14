#!/usr/bin/env bash
# One PC entry point (Git Bash): bash serve/ppu-zw810/glm-5.3-flash/bootstrap.sh [SSH_PORT] [API_PORT]
# Requires the saved PPU image and completed pinned checkpoint; uses the existing xfer helper.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ws=$(cd "$here/../../.." && pwd)
# The shared copy helper; it uses Windows OpenSSH, which can run the ProxyCommand.
. "$ws/lib/xfer.sh"
PORT=${1:?Usage: bootstrap.sh SSH_PORT [API_PORT]}
api_port=${2:-8000}
[[ $PORT =~ ^[0-9]+$ && $api_port =~ ^[0-9]+$ ]] || die 'Ports must be integers'
cd "$ws"
for f in "$here"/{glmctl.sh,bootstrap.sh,test_glmctl.sh} "$ws/lib/server-packages.sh" "$ws/lib/tunnel-key.sh"; do bash -n "$f"; done
bash "$here/test_glmctl.sh"
pwsh.exe -NoProfile -Command '$ErrorActionPreference="Stop"; $env:PYTHONPATH=(Resolve-Path serve/ppu-zw810/glm-5.3-flash).Path; & ./tools/quality/check.ps1 -Files serve/ppu-zw810/glm-5.3-flash/launch_from_ram.py,serve/ppu-zw810/glm-5.3-flash/test_launch_from_ram.py; & ./.venv-benchmark-checks/Scripts/python.exe -B -m unittest discover -s serve/ppu-zw810/glm-5.3-flash -p test_launch_from_ram.py; exit $LASTEXITCODE'
REPLACE=1
set_mode push
d=/root/glm-ppu-validation
[ -r "$ws/server.env" ] || die "Copy server.env.example to server.env and fill it in"
FROM=("$here/glmctl.sh" "$ws/server.env" "$ws/lib/server-packages.sh" "$here/../README.md"
    "$ws/serve/ppu-zw810/glm-5.3-flash/launch_from_ram.py" "$ws/lib/ram_stage.py" "$ws/lib/tunnel-key.sh")
TO=("$d/glmctl.sh" "$d/server.env" "$d/server-packages.sh" "$d/README.md" "$d/launch_from_ram.py" "$d/ram_stage.py" "$d/tunnel-key.sh")
list_sources
copy_all || die 'Transfer incomplete; no launch attempted'
# Missing apt tools first (glmctl needs curl), the gateway's tunnel key and LOGIN_KEY, then the RAM-first start.
on server 'bash /root/glm-ppu-validation/server-packages.sh && bash /root/glm-ppu-validation/tunnel-key.sh /root/glm-ppu-validation/server.env && bash /root/glm-ppu-validation/tunnel-key.sh --login /root/glm-ppu-validation/server.env && API_PORT=$1 bash /root/glm-ppu-validation/glmctl.sh start' "$api_port" < /dev/null
