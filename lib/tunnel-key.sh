#!/usr/bin/env bash
# Let the gateway (n100) open its model tunnel to this GPU server, and nothing else. Runs on the server:
#   bash tunnel-key.sh [--login] [--remove] SERVER_ENV
# Reads TUNNEL_KEY (one public key line, "ssh-ed25519 AAAA... tunnel-only@n100") from SERVER_ENV and
# writes it to ~/.ssh/authorized_keys, limited to port forwarding (any port here or in the cluster
# network; the gateway picks which): no shell. The line is matched by the key itself, not its
# comment, so a rerun replaces it instead of adding a second one; --remove deletes it. Empty
# TUNNEL_KEY: does nothing. --login does the same for LOGIN_KEY, a person's key, with no limits: a
# root shell.
# No from= option: the gateway arrives through the cluster's SSH gateway, so the server never sees its
# address. Refuses on the H3 API host (/root/h3api-tunnel.sh exists), which must not get the key.
set -euo pipefail
remove=
env_file=
var=TUNNEL_KEY
opts='restrict,port-forwarding,command="/bin/false" '
usage() {
    sed -n '2,12s/^# \{0,1\}//p' "$0"
    exit 2
}
for a in "$@"; do
    case $a in
        --login) var=LOGIN_KEY opts= ;;
        --remove) remove=1 ;;
        -*) usage ;;
        *) env_file=$a ;;
    esac
done
[ -n "$env_file" ] && [ -r "$env_file" ] || usage
key=$(sed -n "s/^$var=//p" "$env_file" | tail -n 1)
key=${key#[\"\']}
key=${key%[\"\']}
if [ -z "$key" ]; then
    echo "tunnel-key: $var is empty in $env_file; skipped"
    exit 0
fi
if [ -e "${H3_MARKER:-/root/h3api-tunnel.sh}" ]; then
    echo "tunnel-key: this is the H3 API host; not touching its keys" >&2
    exit 1
fi
if ! [[ $key =~ ^(ssh-ed25519|ssh-rsa|ecdsa-sha2-[a-z0-9]+)\ ([A-Za-z0-9+/]+=*)(\ .*)?$ ]]; then
    echo "tunnel-key: $var is not one public key line" >&2
    exit 1
fi
body=${BASH_REMATCH[2]}
dir=${SSH_DIR:-$HOME/.ssh}
file=$dir/authorized_keys
mkdir -p "$dir"
chmod 700 "$dir"
touch "$file"
tmp=$(mktemp "$file.XXXXXX")
grep -vF -- " $body" "$file" > "$tmp" || [ $? = 1 ]
if [ -n "$remove" ]; then
    echo "tunnel-key: removed the $var key from $file"
else
    printf '%s%s\n' "$opts" "$key" >> "$tmp"
    echo "tunnel-key: $var key in $file${opts:+, port forwarding only}"
fi
chmod 600 "$tmp"
mv "$tmp" "$file"
