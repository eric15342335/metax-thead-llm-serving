#!/usr/bin/env bash
# Offline check of tunnel-key.sh on a fake ~/.ssh. Run from the workspace root in Git Bash or Linux:
#   bash lib/test_tunnel_key.sh
# Writes only under .cache/quality/tunnel-key-tests/; removes nothing.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
r=$PWD/.cache/quality/tunnel-key-tests/$(date +%Y%m%d-%H%M%S)-$$
mkdir -p "$r"
export SSH_DIR=$r/ssh H3_MARKER=$r/no-such-file
k='ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITestKeyBody tunnel-only@n100'
other='ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOtherKey admin@pc'
login='ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAILoginKey person@pc'
printf 'TUNNEL_KEY="%s"\nLOGIN_KEY="%s"\n' "$k" "$login" > "$r/server.env"
printf 'TUNNEL_KEY=\n' > "$r/empty.env"
mkdir -p "$SSH_DIR"
echo "$other" > "$SSH_DIR/authorized_keys"
f=$SSH_DIR/authorized_keys
fail() {
    echo "FAIL $1; files in $r"
    exit 1
}
t() { bash "$here/tunnel-key.sh" "$@" > /dev/null; }

t "$r/server.env"
t "$r/server.env"
[ "$(grep -c TestKeyBody "$f")" = 1 ] || fail "a rerun added a second line"
grep -qx "$other" "$f" || fail "another key was changed"
grep -q '^restrict,port-forwarding,command="/bin/false" ssh-ed25519 ' "$f" ||
    fail "the line lacks the forward-only options"
t --remove "$r/server.env"
! grep -q TestKeyBody "$f" || fail "--remove left the key"
grep -qx "$other" "$f" || fail "--remove touched another key"
t "$r/empty.env"
! grep -q TestKeyBody "$f" || fail "an empty TUNNEL_KEY added a key"
touch "$r/h3api-tunnel.sh"
! H3_MARKER=$r/h3api-tunnel.sh t "$r/server.env" 2> /dev/null || fail "ran on the H3 API host"
H3_MARKER=$r/h3api-tunnel.sh t "$r/empty.env" || fail "an empty TUNNEL_KEY failed on the H3 API host"
! t --bogus "$r/server.env" || fail "accepted an unknown option"
t "$r/server.env"
t --login "$r/server.env"
t --login "$r/server.env"
grep -qx "$login" "$f" || fail "--login did not add the plain key line"
[ "$(grep -c LoginKey "$f")" = 1 ] || fail "a --login rerun added a second line"
grep -q TestKeyBody "$f" || fail "--login removed the tunnel key"
t --login --remove "$r/server.env"
! grep -q LoginKey "$f" || fail "--login --remove left the key"
grep -q TestKeyBody "$f" || fail "--login --remove touched the tunnel key"
echo "ok   tunnel-key and --login add, replace and remove only their own line; files in $r"
