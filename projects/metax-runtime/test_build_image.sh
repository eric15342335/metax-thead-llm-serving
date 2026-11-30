#!/usr/bin/env bash
# Offline checks of build-image.sh with fake curl, docker and pip: a damaged archive or one of another
# commit stops the run, a missing plugin patch stops it, a finished wheel download is not repeated,
# the docker build arguments as derived from the pins, the receipt, no checksum file, no overwrite of a saved image, and
# REUSE_MCOPLIB=1. Run
# from the workspace root: bash projects/metax-runtime/test_build_image.sh
# Writes only under .cache/quality/build-image-tests/; removes nothing.
set -euo pipefail
src=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
t=$PWD/.cache/quality/build-image-tests/$(date +%Y%m%d-%H%M%S)-$$
mkdir -p "$t"
# shellcheck source=build-image.sh
. "$src/build-image.sh"
here=$t
echo 'FROM scratch' > "$t/Dockerfile"
JOBS=24 PYTHON=true
# File names and the tag as build-image.sh derives them from its pins.
mc=mcoplib-${MCOPLIB_COMMIT:0:7}.tar.gz pl=plugin-${PLUGIN_COMMIT:0:7}.tar.gz vl=vllm-${VLLM_COMMIT:0:7}.tar.gz
short=plugin-${PLUGIN_COMMIT:0:7}-vllm-${VLLM_COMMIT:0:7}
sources="--build-arg MCOPLIB_ARCHIVE=$mc --build-arg PLUGIN_ARCHIVE=$pl --build-arg VLLM_ARCHIVE=$vl --build-arg PLUGIN_PATCHES=patches/a.diff --build-arg MCOPLIB_COMMIT=$MCOPLIB_COMMIT --build-arg PLUGIN_COMMIT=$PLUGIN_COMMIT --build-arg VLLM_COMMIT=$VLLM_COMMIT ."
PLUGIN_PATCHES=(patches/a.diff)
mkdir -p "$t/patches"
printf x > "$t/patches/a.diff"
# archive FILE TOP: a gzip tar with one folder TOP, as GitHub names it; each carries the plugin's pin file.
archive() {
    mkdir -p "$t/src/$2/requirements"
    printf 'torch==1\nfoo==1+metax\n' > "$t/src/$2/requirements/maca_private.txt"
    tar -czf "$1" -C "$t/src" "$2"
}
archive "$t/$mc" "mcoplib-$MCOPLIB_COMMIT"
archive "$t/$pl" "vLLM-metax-$PLUGIN_COMMIT"
archive "$t/$vl" "vllm-$VLLM_COMMIT"
fails=0
check() {
    if [ "$2" = "$3" ]; then
        echo "ok   $1"
    else
        echo "FAIL $1"
        diff <(echo "$3") <(echo "$2") || true
        fails=$((fails + 1))
    fi
}
curl() {
    local o
    while [ $# -gt 0 ]; do
        [ "$1" != -o ] || o=$2
        shift
    done
    printf x > "$o"
}
docker() {
    printf '%s\n' "$*" >> "$t/docker.txt"
    case $1 in
        save) printf image > "$3" ;;
        image) echo sha256:feed ;;
    esac
}
run() { (main) > /dev/null 2>&1 && echo finished || echo stopped; }

mv "$t/patches/a.diff" "$t/a.kept"
check "missing plugin patch stops the run before building" "$(run) $(grep -c '^build ' "$t/docker.txt" 2> /dev/null || echo 0)" "stopped 0"
mv "$t/a.kept" "$t/patches/a.diff"
printf '#!/bin/sh\necho pip >> "%s"\n' "$t/pip.txt" > "$t/fake-python"
chmod +x "$t/fake-python"
(cd "$t" && blog=logs/test.log PYTHON=$t/fake-python && prefetch_wheels "$pl" && prefetch_wheels "$pl") > /dev/null 2>&1 || true
check "pins exclude torch, triton and mcoplib" "$(cat "$t/wheelhouse/requirements.txt")" "foo==1+metax"
check "finished download recorded" "$(cmp -s "$t/wheelhouse/requirements.txt" "$t/wheelhouse/downloaded.txt" && echo same)" same
check "a finished wheel download is not repeated" "$(grep -c . "$t/pip.txt")" 1
echo y > "$t/$vl"
check "damaged archive stops the run and is kept" "$(run) $(cat "$t/$vl")" "stopped y"
archive "$t/$vl" vllm-0000000000000000000000000000000000000000
check "archive of another commit stops the run and is kept" "$(run) $(tar -tzf "$t/$vl" | sed -n 1p)" \
    "stopped vllm-0000000000000000000000000000000000000000/"
archive "$t/$vl" "vllm-$VLLM_COMMIT"
check "full run" "$(run)" finished
check "docker build arguments, tag ending in the pins" "$(grep '^build ' "$t/docker.txt" | sed "s/--tag [^ ]*-$short /--tag TAG /")" \
    "build --progress=plain --tag TAG --build-arg JOBS=24 $sources"
check "in-image check and save" "$(grep -c -E "^(run --rm --entrypoint /opt/venv/bin/python .* -I -c |save --output vllm-metax-$short.tar )" "$t/docker.txt")" 2
receipt=$t/logs/build-$short.json
check "receipt" "$(cut -d'"' -f8,12 "$receipt")" "sha256:feed\"compiled"
check "receipt names the workspace commit" "$(grep -o '"workspace_commit": "[^"]*"' "$receipt")" \
    "\"workspace_commit\": \"$(git rev-parse HEAD)\""
check "no checksum file written" "$(ls "$t"/*.sha256 2> /dev/null | grep -c . || true)" 0
check "existing image tar stops the next run" "$(run) $(grep -c '^build ' "$t/docker.txt")" "stopped 1"

# REUSE_MCOPLIB=1, in a second folder: the first one now holds a saved image tar.
here=$t/reuse
mkdir -p "$here"
echo 'FROM scratch' > "$here/Dockerfile"
mkdir -p "$here/patches"
printf x > "$here/patches/a.diff"
archive "$here/$mc" "mcoplib-$MCOPLIB_COMMIT"
archive "$here/$pl" "vLLM-metax-$PLUGIN_COMMIT"
archive "$here/$vl" "vllm-$VLLM_COMMIT"
REUSE_MCOPLIB=1 MCOPLIB_IMAGE_ID=sha256:other
check "reuse with another image ID stops before building" "$(run) $(grep -c '^build ' "$t/docker.txt")" "stopped 1"
MCOPLIB_IMAGE_ID=sha256:feed
check "reuse: full run" "$(run)" finished
check "reuse: docker build arguments" "$(grep '^build ' "$t/docker.txt" | tail -n 1 | sed "s/--tag [^ ]*-$short /--tag TAG /")" \
    "build --progress=plain --tag TAG --build-arg KERNELS=kernels-reused --build-arg MCOPLIB_IMAGE=$MCOPLIB_IMAGE $sources"
check "reuse: receipt names the source image" "$(cut -d'"' -f12 "$here/logs/build-$short.json")" sha256:feed

if [ "$fails" -ne 0 ]; then
    echo "$fails check(s) failed; files in $t"
    exit 1
fi
echo "all build-image checks passed; files in $t"
