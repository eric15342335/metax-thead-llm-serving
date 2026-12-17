#!/usr/bin/env bash
# Put the server tools on a new or rebuilt server, then set them up. Run in Git Bash with the
# instance's current SSH port (it changes whenever the instance restarts):
#   PORT=<ssh-port> serve/c550/bootstrap.sh [--update]
# Copies these, skipping files already copied (same size and modification time) (lib/ is the workspace's lib/):
#   dsctl.sh, README.md, models/*.env, models/*.json, runtimes/*.env and the workspace's server.env -> /root/deepseek-w8a8/
#   lib/{ram_stage.py,server-packages.sh,tunnel-key.sh,log-archive.sh} -> /root/deepseek-w8a8/scripts/
#   lib/{shared_ram_hicache.py,kv_spec_report.py} -> /root/deepseek-w8a8/; embeddinggemma-2/{setup.sh,embed.sh} -> /root/deepseek-w8a8/embeddinggemma-2/
#   the workspace's log-archive.pub.asc, if present (the key LOG_ARCHIVE_KEY names) -> /root/deepseek-w8a8/
#   serve/c550/runtimes/glm-runtime/install-glm-runtime.sh and, once recorded, glm-runtime/glm-runtime.lock
#                                        -> /root/deepseek-w8a8/scripts/
#   serve/c550/patches/{apply.sh,*.diff} -> /root/deepseek-w8a8/patches/
#     (copied, not applied; dsctl.sh refuses a DCP start until it is)
#   serve/c550/runtimes/glm-runtime/{sources/*.tar.gz,vendor-wheels/*.whl} -> /root/glm53-cache/ (not when PROFILE has no RUNTIME=)
#     (pinned archives and MetaX wheels the instance cannot download; about 90 min at 0.5 Mbit/s)
#   anything added to FROM and TO by bootstrap.local.sh (git-ignored, at the workspace root); it
#   may also set LOCAL_SETUP with commands that run on the server after the setup below
# A server file that differs stops the copy; --update renames it to NAME.old-STAMP and copies.
# Then one SSH call: install missing apt tools (curl and others, see server-packages.sh), let
# TUNNEL_KEY forward to this server's ports and LOGIN_KEY log in (see tunnel-key.sh), make the tools
# executable, create logs/ and control.json (inference on) if missing, show ./dsctl.sh status, and
# run LOCAL_SETUP.
# About 4 SSH connections, through Windows OpenSSH (see xfer.sh).
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ws=$(cd "$here/../.." && pwd)
# shellcheck source=../../lib/xfer.sh
. "$ws/lib/xfer.sh"

# Runs on the server; $1 stands in for /root in tests. Changes only what is missing.
SETUP='set -e
r=${1:-/root}
cd "$r/deepseek-w8a8"
bash scripts/server-packages.sh
bash scripts/tunnel-key.sh server.env
bash scripts/tunnel-key.sh --login server.env
chmod 755 dsctl.sh
mkdir -p logs
if [ ! -e control.json ]; then
    echo "{\"allow_inference\": true}" > control.json
    echo "Created control.json (allow_inference true)"
fi
./dsctl.sh status'

[[ ${BASH_SOURCE[0]} == "$0" ]] || return 0 # sourced by test_xfer.sh: SETUP only
case ${1:-} in
    '') ;;
    --update) REPLACE=1 ;;
    *)
        sed -n '2,22s/^# \{0,1\}//p' "$0"
        exit 2
        ;;
esac
[[ $PORT =~ ^[0-9]+$ ]] || die "Set PORT to the instance's current SSH port; it changes whenever the instance restarts"
set_mode push
d=/root/deepseek-w8a8
[ -r "$ws/server.env" ] || die "Copy server.env.example to server.env and fill it in"
FROM=("$here/dsctl.sh" "$here/README.md" "$ws/server.env" "$ws/lib/ram_stage.py" "$ws/lib/server-packages.sh"
    "$ws/lib/tunnel-key.sh" "$ws/lib/log-archive.sh" "$ws/lib/shared_ram_hicache.py"
    "$ws/lib/kv_spec_report.py"
    "$here/embeddinggemma-2/setup.sh" "$here/embeddinggemma-2/embed.sh")
TO=("$d/dsctl.sh" "$d/README.md" "$d/server.env" "$d/scripts/ram_stage.py" "$d/scripts/server-packages.sh"
    "$d/scripts/tunnel-key.sh" "$d/scripts/log-archive.sh" "$d/shared_ram_hicache.py"
    "$d/kv_spec_report.py"
    "$d/embeddinggemma-2/setup.sh" "$d/embeddinggemma-2/embed.sh")
if [ -r "$ws/log-archive.pub.asc" ]; then
    FROM+=("$ws/log-archive.pub.asc")
    TO+=("$d/log-archive.pub.asc")
fi
rt=$here/runtimes/glm-runtime
FROM+=("$rt/install-glm-runtime.sh")
TO+=("$d/scripts/install-glm-runtime.sh")
for f in "$here"/patches/apply.sh "$here"/patches/*.diff; do
    FROM+=("$f")
    TO+=("$d/patches/${f##*/}")
done
for f in "$rt"/{glm-runtime.lock,sources/*.tar.gz,vendor-wheels/*.whl}; do
    [ -e "$f" ] || continue
    # The bundle feeds only profiles with RUNTIME= (vLLM venvs); a deploy of another PROFILE skips it.
    [[ $f == *.lock ]] || [ -z "${PROFILE:-}" ] || grep -q '^RUNTIME=' "$here/models/$PROFILE.env" || continue
    FROM+=("$f")
    case $f in
        *.lock) TO+=("$d/scripts/${f##*/}") ;;
        *) TO+=("/root/glm53-cache/${f#"$rt"/}") ;;
    esac
done
for f in "$here"/models/*.env "$here"/models/*.json "$here"/runtimes/*.env; do
    FROM+=("$f")
    TO+=("$d/${f#"$here"/}")
done
# shellcheck source=/dev/null
if [ -r "$ws/bootstrap.local.sh" ]; then . "$ws/bootstrap.local.sh"; fi
log "Copying ${#FROM[@]} files to $SERVER port $PORT"
list_sources
copy_all || die "Some files were not copied, so nothing was set up; see the list above"
log "Setting up the server"
[ -z "${LOCAL_SETUP:-}" ] || SETUP+=$'\n'$LOCAL_SETUP
on server "$SETUP" < /dev/null
log "Done. Next, on the server: cd /root/deepseek-w8a8 && ./dsctl.sh start"
