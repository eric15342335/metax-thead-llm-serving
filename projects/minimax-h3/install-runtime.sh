#!/usr/bin/env bash
# Isolated H3 build; reuse the existing SDK repacker and retain all artifacts.
set -Eeuo pipefail
h3_here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$h3_here/../../serve/c550/runtimes/glm-runtime/install-glm-runtime.sh"
PREFIX=${H3_ROOT:-/root/minimax-h3}
UV=$PREFIX/tools/bin/uv
export UV_CACHE_DIR=$PREFIX/cache/uv
export UV_DEFAULT_INDEX=${UV_DEFAULT_INDEX:-https://mirrors.aliyun.com/pypi/simple}
export MAX_JOBS=${JOBS:-$(nproc)} CMAKE_BUILD_PARALLEL_LEVEL=${JOBS:-$(nproc)}
mkdir -p "$PREFIX"/{third_party,wheels,logs}
conda_inventory > "$PREFIX/logs/conda-before.txt"
trap '
    h3_status=$?
    conda_inventory > "$PREFIX/logs/conda-after.txt" &&
        cmp "$PREFIX/logs/conda-before.txt" "$PREFIX/logs/conda-after.txt" || h3_status=1
    echo "EXIT=$h3_status stage=${H3_STEP:-start}"
    exit "$h3_status"
' EXIT

clone_source() {
    local name=$1 repo=$2 revision=$3 target=$PREFIX/third_party/$1
    if [ ! -d "$target" ]; then
        git -c http.lowSpeedLimit=1024 -c http.lowSpeedTime=60 clone --depth 1 --branch v0.26.0 "https://github.com/$repo" "$target"
    fi
    [ "$(git -C "$target" rev-parse HEAD)" = "$revision" ] || die "$name source revision differs"
    printf '%s %s\n' "$name" "$revision" >> "$PREFIX/logs/source-commits.txt"
}

H3_STEP=sources
clone_source vllm-metax MetaX-MACA/vLLM-metax 615ac623bdbb8dcbd337436ab9bbff5f263cc3d0
clone_source vllm vllm-project/vllm 568afb3a13806beb53bb2e6bd518269357b237c0
clone_source vllm-omni vllm-project/vllm-omni a4ea67a21b20054dacc6e83952f9bd407e8ee4e7

H3_STEP=repack
sed -i '/^apache-tvm-ffi==0.1.3.dev11$/d; /^tilelang==0.1.9+maca$/d' "$PREFIX/third_party/vllm-metax/requirements/maca.txt"
sed -i 's/mcoplib==0.4.11+ga3b69de.maca3.8.0.25.torch2.10/mcoplib==0.4.13+gcdc10b7.maca3.8.2.6.torch2.10/' "$PREFIX/third_party/vllm-metax/requirements/maca_private.txt"
audio=$h3_here/../../.cache/minimax-h3/vendor/foretoken-13d6c123a1b39a30717433d2516e66f7c7a33f45/deploy/inference-engines/vllm-metax/sdk_audio.py
[ -d "$PREFIX/sdk-wheels" ] || "$SDK_PY" "$audio" "$PREFIX" "$SDK_PY"
repack_sdk "$PREFIX/sdk-wheels" "$PREFIX/third_party/vllm-metax/requirements/maca_private.txt"

H3_STEP=dependencies
py=$PREFIX/.venv/bin/python
FIND=(--find-links "$PREFIX/sdk-wheels")
if [ -d "$PREFIX/vendor-wheels" ]; then FIND+=(--find-links "$PREFIX/vendor-wheels"); fi
if [ -r "$PREFIX/vendor-constraints.txt" ]; then export UV_CONSTRAINT=$PREFIX/vendor-constraints.txt; fi
"$UV" pip install --python "$py" "${FIND[@]}" "$PREFIX"/sdk-wheels/*.whl \
    'cmake>=3.26.1' ninja packaging 'setuptools>=77.0.3,<81' setuptools-scm setuptools-rust wheel jinja2 regex build protobuf

{
    printf 'export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}\n'
    printf 'source %q /opt/maca\n' "$PREFIX/third_party/vllm-metax/env.sh"
    printf 'export CUBRIDGE_HOME=%q\n' "$PREFIX"
    printf 'export CUDA_PATH=%q\n' "$PREFIX/cu-bridge/CUDA_DIR"
    printf 'source %q\n' "$PREFIX/.venv/bin/activate"
    printf 'export CUDA_VISIBLE_DEVICES=0,1,2,3 MACA_VISIBLE_DEVICES=0,1,2,3\n'
} > "$PREFIX/activate"
source "$PREFIX/activate"
export USE_PRECOMPILED_KERNEL=1
H3_STEP=build
VLLM_TARGET_DEVICE=cuda SETUPTOOLS_SCM_PRETEND_VERSION=0.26.0 "$UV" build --python "$py" --wheel --no-build-isolation --out-dir "$PREFIX/wheels" "$PREFIX/third_party/vllm-metax"
VLLM_TARGET_DEVICE=empty VLLM_VERSION_OVERRIDE=0.26.0+empty "$UV" build --python "$py" --wheel --no-build-isolation --out-dir "$PREFIX/wheels" "$PREFIX/third_party/vllm"
VLLM_OMNI_TARGET_DEVICE=cpu VLLM_OMNI_VERSION_OVERRIDE=0.26.0 "$UV" build --python "$py" --wheel --no-build-isolation --out-dir "$PREFIX/wheels" "$PREFIX/third_party/vllm-omni"

H3_STEP=install
"$UV" pip install --python "$py" "${FIND[@]}" "$PREFIX"/wheels/*.whl
# User authorized ignoring this adapter's Python >=3.12 metadata on Python 3.10.
VLLM_OMNI_VERSION_OVERRIDE=0.26.0 "$UV" pip install --python "$py" --ignore-requires-python --no-build-isolation "${FIND[@]}" "$PREFIX/src/vllm-omni-metax"
"$UV" pip check --python "$py"
"$UV" pip freeze --python "$py" > "$PREFIX/requirements.lock"
vllm --version
echo 'RUNTIME INSTALLED'
