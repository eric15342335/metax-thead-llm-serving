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
printf 'TUNNEL_KEY="%s"\n' "$k" > "$r/server.env"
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
grep -q '^restrict,port-forwarding,permitopen="127.0.0.1:8000",command="/bin/false" ssh-ed25519 ' "$f" ||
    fail "the line lacks the 8000-only options"
t --allow-8001 "$r/server.env"
[ "$(grep -c TestKeyBody "$f")" = 1 ] || fail "--allow-8001 added a second line"
grep -q 'permitopen="127.0.0.1:8000",permitopen="127.0.0.1:8001",' "$f" || fail "--allow-8001 did not open 8001"
t --remove "$r/server.env"
! grep -q TestKeyBody "$f" || fail "--remove left the key"
grep -qx "$other" "$f" || fail "--remove touched another key"
t "$r/empty.env"
! grep -q TestKeyBody "$f" || fail "an empty TUNNEL_KEY added a key"
touch "$r/h3api-tunnel.sh"
! H3_MARKER=$r/h3api-tunnel.sh t "$r/server.env" 2> /dev/null || fail "ran on the H3 API host"
H3_MARKER=$r/h3api-tunnel.sh t "$r/empty.env" || fail "an empty TUNNEL_KEY failed on the H3 API host"
! t --bogus "$r/server.env" || fail "accepted an unknown option"
echo "ok   tunnel-key adds, replaces, widens and removes only its own line; files in $r"
