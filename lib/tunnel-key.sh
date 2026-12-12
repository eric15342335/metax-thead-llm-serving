#!/usr/bin/env bash
# Let the gateway (n100) open its model tunnel to this GPU server, and nothing else. Runs on the server:
#   bash tunnel-key.sh [--allow-8001] [--remove] SERVER_ENV
# Reads TUNNEL_KEY (one public key line, "ssh-ed25519 AAAA... tunnel-only@n100") from SERVER_ENV and
# writes it to ~/.ssh/authorized_keys, limited to forwarding 127.0.0.1:8000, plus 8001 with
# --allow-8001: no shell, no other port. The line is matched by the key itself, not its comment, so a
# rerun replaces it instead of adding a second one; --remove deletes it. Empty TUNNEL_KEY: does nothing.
# No from= option: the gateway arrives through the cluster's SSH gateway, so the server never sees its
# address. Refuses on the H3 API host (/root/h3api-tunnel.sh exists), which must not get the key.
set -euo pipefail
ports=(8000)
remove=
env_file=
for a in "$@"; do
    case $a in
        --allow-8001) ports+=(8001) ;;
        --remove) remove=1 ;;
        -*) env_file= && break ;;
        *) env_file=$a ;;
    esac
done
if [ -z "$env_file" ] || [ ! -r "$env_file" ]; then
    sed -n '2,9s/^# \{0,1\}//p' "$0"
    exit 2
fi
if [ -e "${H3_MARKER:-/root/h3api-tunnel.sh}" ]; then
    echo "tunnel-key: this is the H3 API host; not touching its keys" >&2
    exit 1
fi
key=$(sed -n 's/^TUNNEL_KEY=//p' "$env_file" | tail -n 1)
key=${key#[\"\']}
key=${key%[\"\']}
if [ -z "$key" ]; then
    echo "tunnel-key: TUNNEL_KEY is empty in $env_file; skipped"
    exit 0
fi
if ! [[ $key =~ ^(ssh-ed25519|ssh-rsa|ecdsa-sha2-[a-z0-9]+)\ ([A-Za-z0-9+/]+=*)(\ .*)?$ ]]; then
    echo "tunnel-key: TUNNEL_KEY is not one public key line" >&2
    exit 1
fi
body=${BASH_REMATCH[2]}
dir=${SSH_DIR:-$HOME/.ssh}
file=$dir/authorized_keys
mkdir -p "$dir"
chmod 700 "$dir"
touch "$file"
tmp=$(mktemp "$file.XXXXXX")
grep -vF -- " $body" "$file" > "$tmp" || true
if [ -n "$remove" ]; then
    echo "tunnel-key: removed the tunnel key from $file"
else
    opts='restrict,port-forwarding'
    for p in "${ports[@]}"; do opts+=",permitopen=\"127.0.0.1:$p\""; done
    printf '%s,command="/bin/false" %s\n' "$opts" "$key" >> "$tmp"
    echo "tunnel-key: tunnel key in $file, forwarding only to port(s) ${ports[*]}"
fi
chmod 600 "$tmp"
mv "$tmp" "$file"
