#!/usr/bin/env bash
# Offline check of log-archive.sh with a throwaway gpg key and a stand-in zstd. Run from the
# workspace root in Git Bash or Linux:
#   bash lib/test_log_archive.sh
# Writes under .cache/quality/log-archive-tests/, except the two keyrings: gpg-agent's socket path
# must stay short, so they go to mktemp folders that the test stops and removes at the end.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
r=$PWD/.cache/quality/log-archive-tests/$(date +%Y%m%d-%H%M%S)-$$
mkdir -p "$r/bin"
keys=$(mktemp -d)
mkdir "$keys/secret" "$keys/public"
chmod 700 "$keys/secret" "$keys/public" 2> /dev/null || true
fail() {
    echo "FAIL $1; files in $r"
    exit 1
}
# Stand-in zstd: copies for -o, accepts -t, so the test needs no zstd on the PC.
cat > "$r/bin/zstd" <<'EOF'
#!/usr/bin/env bash
out='' in=''
while [ $# -gt 0 ]; do
    case $1 in -t) exit 0 ;; -o) out=$2; shift ;; --) in=$2; shift ;; esac
    shift
done
cp -- "$in" "$out"
EOF
# Stand-ins for what MSYS lacks: ps -o stat= (a PID named in zombies/ reports Z) and sync FILE.
mkdir -p "$r/zombies"
cat > "$r/bin/ps" <<PS
#!/usr/bin/env bash
[ "\$1 \$2 \$3" = "-o stat= -p" ] || exit 2
if [ -e "$r/zombies/\$4" ]; then echo Z; elif kill -0 "\$4" 2> /dev/null; then echo S; else exit 1; fi
PS
printf '#!/usr/bin/env bash\nexit 0\n' > "$r/bin/sync"
chmod +x "$r/bin/zstd" "$r/bin/ps" "$r/bin/sync"
PATH=$r/bin:$PATH
gpg --homedir "$keys/secret" --batch --quiet --passphrase '' --quick-gen-key 'log archive test <test@example.invalid>' \
    default default never 2> /dev/null
gpg --homedir "$keys/secret" --batch --armor --export > "$r/pub.asc"
sub=$(gpg --homedir "$keys/secret" --batch --with-colons --list-keys 2> /dev/null | awk -F: '$1 == "sub" { s = 1 } s && $1 == "fpr" { print $10; exit }')
export LOG_ARCHIVE_KEY=$sub LOG_ARCHIVE_PUBKEY=$r/pub.asc LOG_ARCHIVE_GNUPGHOME=$keys/public LOG_ARCHIVE_ROOT=$r
export ZSTD=$r/bin/zstd INTERVAL=1
a() { bash "$here/log-archive.sh" "$@" > "$r/last.log" 2>&1; }
plain() { gpg --homedir "$keys/secret" --batch --quiet --decrypt "$1" 2> /dev/null; }

d=$r/requests/20261213-070000
mkdir -p "$d"
echo '{"event":"a"}' > "$d/host_0.log.2026-12-13_07-00"
echo '{"event":"b"}' > "$d/host_0.log"
a "$d" "$r/archive" || fail "a final pass failed: $(cat "$r/last.log")"
[ ! -e "$d" ] || fail "the emptied request folder was left"
[ "$(plain "$r/archive/20261213-070000_host_0.log.2026-12-13_07-00.zst.gpg")" = '{"event":"a"}' ] ||
    fail "the rotated file does not decrypt to its plaintext"
[ "$(plain "$r/archive/20261213-070000_host_0.log.zst.gpg")" = '{"event":"b"}' ] || fail "the last file was not archived"
! ls -A "$r/archive" | grep -q '^\.' || fail "temporary files were left in the archive"
! find "$keys/public" -name '*.key' -o -name 'secring.gpg' | grep -q . || fail "the archive keyring holds a secret key"

d=$r/requests/20261213-080000
mkdir -p "$d"
echo rotated > "$d/host_0.log.2026-12-13_08-00"
echo live > "$d/host_0.log"
sleep 15 &
bash "$here/log-archive.sh" --server-pid $! "$d" "$r/archive" > "$r/watch.log" 2>&1 &
watcher=$!
for _ in $(seq 10); do [ -e "$d/host_0.log.2026-12-13_08-00" ] && sleep 1; done
[ ! -e "$d/host_0.log.2026-12-13_08-00" ] || fail "a rotated file was not archived while the server ran"
[ -e "$d/host_0.log" ] || fail "the live file was archived while the server ran"
wait "$watcher" || fail "the watcher failed: $(cat "$r/watch.log")"
[ -s "$r/archive/20261213-080000_host_0.log.zst.gpg" ] || fail "the live file was not archived after the server stopped"

d=$r/requests/20261213-083000
mkdir -p "$d"
echo last > "$d/host_0.log"
sleep 30 &
zombie=$!
touch "$r/zombies/$zombie"
timeout 20 bash "$here/log-archive.sh" --server-pid "$zombie" "$d" "$r/archive" > "$r/zombie.log" 2>&1 ||
    fail "the archiver waited on a zombie server: $(cat "$r/zombie.log")"
kill "$zombie"
[ -s "$r/archive/20261213-083000_host_0.log.zst.gpg" ] || fail "the last file was not archived after the server became a zombie"

d=$r/requests/20261213-090000
mkdir -p "$d"
echo keep > "$d/host_0.log"
ZSTD=false a "$d" "$r/archive" || true
[ "$(cat "$d/host_0.log")" = keep ] || fail "a failed compression lost the plaintext"
! ls -A "$r/archive" | grep -q '^\.' || fail "a failed pass left temporary files"

echo again > "$d/host_0.log.2026-12-13_09-00"
touch "$r/archive/20261213-090000_host_0.log.2026-12-13_09-00.zst.gpg"
a "$d" "$r/archive" || fail "the retry pass failed: $(cat "$r/last.log")"
[ "$(plain "$r/archive/20261213-090000_host_0.log.2026-12-13_09-00.zst.gpg")" = again ] ||
    fail "an empty leftover archive counted as done"
[ "$(plain "$r/archive/20261213-090000_host_0.log.zst.gpg")" = keep ] || fail "the kept plaintext was not archived on retry"

mkdir -p "$r/outside/x"
echo stay > "$r/outside/x/host_0.log"
! LOG_ARCHIVE_ROOT=$r/requests a "$r/outside/x" "$r/archive" || fail "archived a folder outside LOG_ARCHIVE_ROOT"
[ -e "$r/outside/x/host_0.log" ] || fail "deleted a file outside LOG_ARCHIVE_ROOT"
! a "$r/requests/only-one-arg" || fail "accepted one argument"
mkdir -p "$r/requests/k"
! LOG_ARCHIVE_KEY=0000000000000000000000000000000000000000 a "$r/requests/k" "$r/archive" ||
    fail "started with a key it cannot encrypt to"
a --self-test || fail "the self-test failed: $(cat "$r/last.log")"
! LOG_ARCHIVE_KEY=0000000000000000000000000000000000000000 a --self-test || fail "the self-test passed a key it cannot encrypt to"
! ZSTD=false a --self-test || fail "the self-test passed without a working zstd"
! a --self-test extra || fail "the self-test accepted an extra argument"

gpgconf --homedir "$keys/secret" --kill gpg-agent 2> /dev/null || true
gpgconf --homedir "$keys/public" --kill gpg-agent 2> /dev/null || true
rm -rf -- "$keys"
echo "ok   log-archive encrypts, deletes only archived plaintext, keeps it on failure; files in $r"
