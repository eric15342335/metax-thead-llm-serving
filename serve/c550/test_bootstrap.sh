#!/usr/bin/env bash
# Offline check of the bootstrap.sh setup step on a fake /root: run twice, then once more with
# inference switched off. Then the copy step, with a fake ssh and sftp, on a copy of the server
# files with a test server.env. Run from the workspace root in Git Bash or Linux:
#   bash serve/c550/test_bootstrap.sh
# Writes only under .cache/quality/bootstrap-tests/; removes nothing.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
r=$PWD/.cache/quality/bootstrap-tests/$(date +%Y%m%d-%H%M%S)-$$
mkdir -p "$r/deepseek-w8a8/scripts"
# shellcheck source=bootstrap.sh
. "$here/bootstrap.sh"
printf '#!/bin/sh\necho status-ran\n' > "$r/deepseek-w8a8/dsctl.sh"
printf 'echo packages-ran\n' > "$r/deepseek-w8a8/scripts/server-packages.sh"
printf 'echo key-ran\n' > "$r/deepseek-w8a8/scripts/tunnel-key.sh"
bash -c "$SETUP" _ "$r" > "$r/setup-1.txt"
bash -c "$SETUP" _ "$r" > "$r/setup-2.txt"
echo '{"allow_inference": false}' > "$r/deepseek-w8a8/control.json"
bash -c "$SETUP" _ "$r" > "$r/setup-3.txt"
if grep -q false "$r/deepseek-w8a8/control.json" && [ -d "$r/deepseek-w8a8/logs" ] &&
    grep -q "Created control.json" "$r/setup-1.txt" && ! grep -q Created "$r/setup-2.txt" &&
    [ "$(grep -h -c status-ran "$r"/setup-*.txt | tr -d '\n')" = 111 ] &&
    [ "$(grep -h -c packages-ran "$r"/setup-*.txt | tr -d '\n')" = 111 ] &&
    [ "$(grep -h -c key-ran "$r"/setup-*.txt | tr -d '\n')" = 222 ]; then
    echo "ok   setup installs packages and keeps an existing control.json; files in $r"
else
    echo "FAIL setup check; files in $r"
    exit 1
fi

# The copy step: the fake sftp records each put instead of copying, and the fake ssh lists what
# was put with its source's size and time, so a second round finds everything in place.
w=$r/ws
mkdir -p "$w/serve/c550/runtimes/glm-runtime" "$r/bin"
cp -r "$here/../../lib" "$w/"
cp -r "$here/bootstrap.sh" "$here/dsctl.sh" "$here/README.md" "$here/models" "$here/patches" "$here/embeddinggemma-2" \
    "$w/serve/c550/"
cp "$here"/runtimes/*.env "$w/serve/c550/runtimes/"
cp "$here/runtimes/glm-runtime/install-glm-runtime.sh" "$w/serve/c550/runtimes/glm-runtime/"
mkdir -p "$w/serve/c550/runtimes/glm-runtime/sources"
echo x > "$w/serve/c550/runtimes/glm-runtime/sources/fake.tar.gz"
printf 'SERVER=root@test\nFORBIDDEN=/staff\n' > "$w/server.env"
cat > "$r/bin/sftp" << 'EOF'
#!/usr/bin/env bash
while IFS= read -r line; do
    eval "set -- $line"
    if [ "$1" = put ]; then printf '%s\t%s\n' "$4" "$3" >> "$FAKE_SENT"; fi
done
EOF
cat > "$r/bin/ssh" << 'EOF'
#!/usr/bin/env bash
case ${*: -1} in
    *stat*-L*)
        while IFS= read -r p; do
            src=$(awk -F '\t' -v p="$p" '$1 == p { s = $2 } END { print s }' "$FAKE_SENT" 2> /dev/null)
            if [ -n "$src" ]; then
                printf '%s\t%s\t%s\n' "$(stat -L -c %s -- "$src")" "$(stat -L -c %Y -- "$src")" "$p"
            fi
        done
        ;;
    *) echo setup-ran ;;
esac
EOF
chmod +x "$r/bin/sftp" "$r/bin/ssh"
: > "$r/sent.tsv"
code=0
FAKE_SENT=$r/sent.tsv PATH=$r/bin:$PATH SSH=ssh PORT=1 bash "$w/serve/c550/bootstrap.sh" > "$r/bootstrap.txt" 2>&1 ||
    code=$?
if [ $code = 0 ] && grep -qxF "/root/deepseek-w8a8/shared_ram_hicache.py	$w/lib/shared_ram_hicache.py" "$r/sent.tsv" &&
    grep -qxF "/root/deepseek-w8a8/embeddinggemma-2/embed.sh	$w/serve/c550/embeddinggemma-2/embed.sh" "$r/sent.tsv" &&
    grep -q setup-ran "$r/bootstrap.txt"; then
    echo "ok   bootstrap copies the HiCache backend and the embedding scripts; files in $r"
else
    echo "FAIL bootstrap copy check (exit $code); files in $r"
    exit 1
fi

# The vLLM runtime bundle goes only with no PROFILE or a profile that sets RUNTIME=.
bundle() {
    : > "$r/sent-$1.tsv"
    FAKE_SENT=$r/sent-$1.tsv PATH=$r/bin:$PATH SSH=ssh PORT=1 PROFILE=$1 bash "$w/serve/c550/bootstrap.sh" > /dev/null 2>&1
    grep -c '/root/glm53-cache/sources/fake.tar.gz' "$r/sent-$1.tsv" || true
}
if [ "$(grep -c glm53-cache/sources/fake.tar.gz "$r/sent.tsv")" = 1 ] &&
    [ "$(bundle glm-5.3-flash-w8a8-int8-v2)" = 1 ] && [ "$(bundle glm-5.3-flash-w8a8-int8-v3-sglang)" = 0 ]; then
    echo "ok   the runtime bundle goes only to profiles that set RUNTIME="
else
    echo "FAIL runtime bundle check; files in $r"
    exit 1
fi
