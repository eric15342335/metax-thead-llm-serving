#!/usr/bin/env bash
# Offline checks of xfer.sh (fake ssh, sftp and sleep; the "server" is a local folder), plus
# real OpenSSH sftp against a local sftp-server. Run from the workspace root in Git Bash or Linux:
#   bash lib/test_xfer.sh
# Writes only under .cache/quality/xfer-tests/; removes nothing.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
t=$PWD/.cache/quality/xfer-tests/$(date +%Y%m%d-%H%M%S)-$$
mkdir -p "$t/bin" "$t/pc/models/sub" "$t/server"
cat > "$t/bin/ssh" << 'EOF'
#!/usr/bin/env bash
echo ssh >> "$FAKE_LOG"
exec bash -c "${@: -1}"
EOF
cat > "$t/bin/sftp" << 'EOF'
#!/usr/bin/env bash
# put/get/reput/reget/-mkdir on local files; with FAKE_CUT=N a new copy stops after N bytes.
echo sftp >> "$FAKE_LOG"
while IFS= read -r line; do
    eval "set -- $line"
    echo "$*" >> "$FAKE_LOG"
    case $1 in
        -mkdir) mkdir "$2" 2> /dev/null || true ;;
        put | get)
            if [ -n "${FAKE_CUT:-}" ]; then
                head -c "$FAKE_CUT" "$3" > "$4"
                exit 1
            fi
            cat "$3" > "$4"
            touch -r "$3" "$4" # what -p does
            ;;
        reput | reget) tail -c +"$(($(stat -c %s "$4") + 1))" "$3" >> "$4" && touch -r "$3" "$4" ;;
    esac
done
EOF
printf '#!/bin/sh\n' > "$t/bin/sleep"
printf '#!/bin/sh\necho sha256sum >> "$FAKE_LOG"\nexit 1\n' > "$t/bin/sha256sum"
chmod +x "$t/bin/ssh" "$t/bin/sftp" "$t/bin/sleep" "$t/bin/sha256sum"
real_sftp=$(command -v sftp)
export PATH=$t/bin:$PATH
export SSH=ssh PORT=1 # the fake ssh above; any port
printf 'SERVER=root@test\nFORBIDDEN=/staff\n' > "$t/server.env"
export SERVER_ENV=$t/server.env
printf 'alpha\n' > "$t/pc/models/a.env"
printf 'bravo bravo\n' > "$t/pc/models/sub/b.txt"
head -c 1000 /dev/urandom > "$t/pc/c.bin"
# Sources older than anything the test writes, so a copy made now never looks finished.
touch -d '2026-01-01 00:00:00' "$t/pc/models/a.env" "$t/pc/models/sub/b.txt" "$t/pc/c.bin"
fails=0
n=0

# x ARGS...: run xfer.sh with a fresh call log; sets code and log.
x() {
    n=$((n + 1))
    log=$t/calls-$n.log
    code=0
    FAKE_LOG=$log bash "$here/xfer.sh" "$@" > "$t/out-$n.txt" 2>&1 || code=$?
}
count() { grep -c "^$1\$" "$log" 2> /dev/null || true; }
check() {
    if eval "$2"; then
        echo "ok   $1"
    else
        echo "FAIL $1 (exit $code, output $t/out-$n.txt)"
        fails=$((fails + 1))
    fi
}
x push "$t/pc/models" "$t/server/d/models"
check "push a folder: 3 connections, no hashing, copies equal" \
    '[ $code = 0 ] && [ "$(count ssh) $(count sftp) $(count sha256sum)" = "2 1 0" ] && diff -r "$t/pc/models" "$t/server/d/models"'
x push "$t/pc/models" "$t/server/d/models"
check "push again: one listing, no sftp" '[ $code = 0 ] && [ "$(count ssh) $(count sftp)" = "1 0" ]'
x pull "$t/server/d/models" "$t/pc/pulled"
check "pull a folder" '[ $code = 0 ] && diff -r "$t/pc/models" "$t/pc/pulled"'
FAKE_CUT=300 x push "$t/pc/c.bin" "$t/server/c.bin"
check "broken push resumes with reput" \
    '[ $code = 0 ] && grep -q "^reput -p" "$log" && cmp -s "$t/pc/c.bin" "$t/server/c.bin"'
printf 'other\n' > "$t/server/d/models/a.env"
x push "$t/pc/models" "$t/server/d/models"
check "same-size server file with another time is reported and kept" \
    '[ $code = 1 ] && grep -q "NOT COPIED" "$t/out-$n.txt" && [ "$(cat "$t/server/d/models/a.env")" = other ]'
x push "$t/pc/models" "$t/server/d/models" --replace
check "--replace renames it aside, then copies" \
    '[ $code = 0 ] && cmp -s "$t/pc/models/a.env" "$t/server/d/models/a.env" && [ "$(cat "$t/server/d/models/a.env.old-"*)" = other ]'
mkdir -p "$t/server/old"
printf 'al\n' > "$t/server/old/a.env"
touch -d '2025-01-01' "$t/server/old/a.env"
x push "$t/pc/models/a.env" "$t/server/old/a.env"
check "shorter copy older than the source is reported, not resumed" \
    '[ $code = 1 ] && grep -q "NOT COPIED" "$t/out-$n.txt" && ! grep -q "^reput" "$log" && [ "$(cat "$t/server/old/a.env")" = al ]'
printf 'bravo bravo and more\n' > "$t/server/old/b.txt"
x push "$t/pc/models/sub/b.txt" "$t/server/old/b.txt"
check "larger server file is reported and kept" \
    '[ $code = 1 ] && [ "$(cat "$t/server/old/b.txt")" = "bravo bravo and more" ]'
head -c 123 "$t/server/c.bin" > "$t/pc/partial.bin"
x pull "$t/server/c.bin" "$t/pc/partial.bin"
check "partial pull resumes with reget" \
    '[ $code = 0 ] && grep -q "^reget -p" "$log" && cmp -s "$t/server/c.bin" "$t/pc/partial.bin"'
x push "$t/pc/c.bin" server/relative.bin
check "relative server path refused before connecting" '[ $code = 1 ] && [ ! -e "$log" ]'
x pull /staff/x "$t/pc/x"
check "staff folder refused before connecting" '[ $code = 1 ] && [ ! -e "$log" ]'
PORT= x push "$t/pc/c.bin" "$t/server/never.bin"
check "missing PORT refused before connecting" '[ $code = 1 ] && [ ! -e "$log" ]'
SERVER_ENV=/dev/null x push "$t/pc/c.bin" "$t/server/never.bin"
check "missing SERVER refused before connecting" '[ $code = 1 ] && [ ! -e "$log" ]'

# The same copies through the real OpenSSH sftp, talking to a local sftp-server (no network).
for sftp_server in /usr/lib/ssh/sftp-server.exe /usr/lib/ssh/sftp-server /usr/lib/openssh/sftp-server; do
    if [ -x "$sftp_server" ]; then break; fi
done
if [ -x "$sftp_server" ]; then
    mkdir -p "$t/real"
    printf '#!/usr/bin/env bash\necho sftp >> "$FAKE_LOG"\nexec %q -D %q\n' "$real_sftp" "$sftp_server" > "$t/real/sftp"
    chmod +x "$t/real/sftp"
    PATH=$t/real:$PATH x push "$t/pc/models" "$t/server/real/models"
    check "real sftp: push a folder" '[ $code = 0 ] && diff -r "$t/pc/models" "$t/server/real/models"'
    head -c 400 "$t/pc/c.bin" > "$t/server/real/c.bin"
    PATH=$t/real:$PATH x push "$t/pc/c.bin" "$t/server/real/c.bin"
    check "real sftp: partial push resumes with reput" \
        '[ $code = 0 ] && grep -q "reput -p" "$t/out-$n.txt" && cmp -s "$t/pc/c.bin" "$t/server/real/c.bin"'
    head -c 77 "$t/pc/c.bin" > "$t/pc/real-partial.bin"
    PATH=$t/real:$PATH x pull "$t/server/real/c.bin" "$t/pc/real-partial.bin"
    check "real sftp: partial pull resumes with reget" \
        '[ $code = 0 ] && grep -q "reget -p" "$t/out-$n.txt" && cmp -s "$t/pc/c.bin" "$t/pc/real-partial.bin"'
else
    echo "skip real sftp checks: no local sftp-server"
fi

if [ "$fails" -ne 0 ]; then
    echo "$fails check(s) failed; files in $t"
    exit 1
fi
echo "all xfer checks passed; files in $t"
