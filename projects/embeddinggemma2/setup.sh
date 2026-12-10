#!/bin/bash
# Installs a CPU-only EmbeddingGemma 2 environment on a GPU node and downloads the model
# to the network store. /opt/conda (the SGLang server's Python) is left untouched.
# Usage: setup.sh MODEL_STORE   (MODEL_STORE as in server.env)
set -euo pipefail

STORE=${1:?usage: setup.sh MODEL_STORE}
BASE=$(cd "$(dirname "$0")" && pwd)
MODEL_DIR=$STORE/embeddinggemma-2
UV_DIR=/root/tools/uv
MIRROR=http://mirrors.aliyun.com/pypi/simple
TORCH_INDEX=https://download.pytorch.org/whl/cpu
# No package cache on the node's own disk: it counts toward the saved image size.
export UV_NO_CACHE=1 UV_HTTP_TIMEOUT=300

log() { printf '%s %s\n' "$(date '+%F %T')" "$*"; }

if [ ! -x "$UV_DIR/uv" ]; then
    # astral.sh and GitHub are unreachable from the node, so take the binary out of the PyPI wheel.
    log "Fetching uv from the PyPI mirror"
    mkdir -p "$UV_DIR"
    page=$(curl -sSf "$MIRROR/uv/")
    wheel=$(grep -o 'uv-0\.[0-9.]*-py3-none-manylinux_2_17_x86_64[^"#]*whl' <<<"$page" | sort -uV | tail -1)
    href=$(grep -o "[^\"]*$wheel" <<<"$page" | head -1)
    case $href in http*) url=$href ;; *) url=http://mirrors.aliyun.com/pypi/${href#../../} ;; esac
    tmp=$(mktemp -d)
    curl -sSfL -o "$tmp/$wheel" "$url"
    /opt/conda/bin/python -m zipfile -e "$tmp/$wheel" "$tmp/unpacked"
    install -m 755 "$tmp"/unpacked/uv-*.data/scripts/uv "$UV_DIR/uv"
    rm -rf "$tmp"
fi
UV=$UV_DIR/uv
"$UV" --version

[ -d "$BASE/.venv" ] || "$UV" venv --python /opt/conda/bin/python3.12 "$BASE/.venv"
export VIRTUAL_ENV=$BASE/.venv
log "Installing CPU torch, torchvision and Pillow"
"$UV" pip install --index-url "$TORCH_INDEX" --extra-index-url "$MIRROR" \
    --index-strategy unsafe-best-match torch torchvision pillow
log "Installing transformers>=5.19, sentence-transformers and modelscope-hub 0.5.1"
"$UV" pip install --index-url "$MIRROR" "transformers>=5.19" sentence-transformers "modelscope-hub==0.5.1"

log "Downloading google/embeddinggemma-2 to $MODEL_DIR"
"$BASE/.venv/bin/python" -u -m modelscope_hub.cli.main download google/embeddinggemma-2 \
    --local-dir "$MODEL_DIR" --max-workers 4
log "SETUP DONE"
