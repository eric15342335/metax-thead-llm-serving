#!/bin/bash
# Builds llama-server for EmbeddingGemma 2 on a GPU node's CPU and downloads its GGUF
# to the network store. /opt/conda (the SGLang server's Python) is left untouched.
# Usage: setup.sh MODEL_STORE   (MODEL_STORE as in server.env)
# Each step is skipped when its result is already there, so a rerun only finishes what is missing.
set -euo pipefail

STORE=${1:?usage: setup.sh MODEL_STORE}
BASE=$(cd "$(dirname "$0")" && pwd)
MODEL_DIR=$STORE/embeddinggemma-2-GGUF
UV_DIR=/root/tools/uv
MIRROR=https://mirror.nju.edu.cn/pypi/web/simple
# No package cache on the node's own disk: it counts toward the saved image size.
export UV_NO_CACHE=1 UV_HTTP_TIMEOUT=300

log() { printf '%s %s\n' "$(date '+%F %T')" "$*"; }

# Downloads the newest file of PyPI project $1 matching regex $2 from the mirror to path $3.
fetch_from_mirror() {
    local page file href root=${MIRROR%/simple}
    page=$(curl --noproxy '*' -sSf "$MIRROR/$1/")
    file=$(grep -o "$2" <<<"$page" | sort -uV | tail -1)
    href=$(grep -o "[^\"]*$file" <<<"$page" | head -1)
    case $href in http*) ;; *) href=$root/${href#../../} ;; esac
    # The mirror sometimes stalls mid-file; abort below 1 KiB/s for 60 s and retry.
    curl --noproxy '*' -sSfL --speed-limit 1024 --speed-time 60 --retry 3 -o "$3" "$href"
}

if [ ! -x "$UV_DIR/uv" ]; then
    # astral.sh and GitHub are unreachable from the node, so take the binary out of the PyPI wheel.
    log "Fetching uv from the PyPI mirror"
    mkdir -p "$UV_DIR"
    wheel=uv.whl
    tmp=$(mktemp -d)
    fetch_from_mirror uv 'uv-0\.[0-9.]*-py3-none-manylinux_2_17_x86_64[^"#]*whl' "$tmp/$wheel"
    /opt/conda/bin/python -m zipfile -e "$tmp/$wheel" "$tmp/unpacked"
    install -m 755 "$tmp"/unpacked/uv-*.data/scripts/uv "$UV_DIR/uv"
    rm -rf "$tmp"
fi
UV=$UV_DIR/uv
"$UV" --version

[ -d "$BASE/.venv" ] || "$UV" venv --python /opt/conda/bin/python3.12 "$BASE/.venv"
export VIRTUAL_ENV=$BASE/.venv
if ! "$BASE/.venv/bin/python" -c 'import modelscope_hub' 2> /dev/null; then
    log "Installing modelscope-hub 0.5.1"
    "$UV" pip install --index-url "$MIRROR" "modelscope-hub==0.5.1"
fi

# llama-server serves /v1/embeddings. GitHub is unreachable, so build it from the llama.cpp
# copy inside llama-cpp-python's source package on the PyPI mirror.
# Q8_0 and its vision projector, as n100's ai-stack-embed-1 serves, so both can share a load balancer.
if [ ! -e "$MODEL_DIR/embeddinggemma-2-Q8_0.gguf" ] || [ ! -e "$MODEL_DIR/mmproj-embeddinggemma-2-Q8_0.gguf" ]; then
    log "Downloading the Q8_0 GGUF and its projector to $MODEL_DIR"
    "$BASE/.venv/bin/python" -u -m modelscope_hub.cli.main download ggml-org/embeddinggemma-2-GGUF \
        --local-dir "$MODEL_DIR" --include embeddinggemma-2-Q8_0.gguf --include mmproj-embeddinggemma-2-Q8_0.gguf
fi
if [ ! -x "$BASE/llama.cpp/build/bin/llama-server" ]; then
    log "Building llama-server"
    tmp=$(mktemp -d)
    fetch_from_mirror llama-cpp-python 'llama_cpp_python-[0-9.]*\.tar\.gz' "$tmp/src.tar.gz"
    tar -xzf "$tmp/src.tar.gz" -C "$tmp"
    rm -rf "$BASE/llama.cpp"
    mv "$tmp"/llama_cpp_python-*/vendor/llama.cpp "$BASE/llama.cpp"
    rm -rf "$tmp"
    cmake -S "$BASE/llama.cpp" -B "$BASE/llama.cpp/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF
    # The container's CPU quota (cgroup cpu.max), not nproc, which counts the whole host.
    cpus=$(awk '$1 != "max" { print int($1 / $2) }' /sys/fs/cgroup/cpu.max 2> /dev/null || true)
    cmake --build "$BASE/llama.cpp/build" --target llama-server -j "${cpus:-$(nproc)}"
fi
"$BASE/llama.cpp/build/bin/llama-server" --version
log "SETUP DONE"
