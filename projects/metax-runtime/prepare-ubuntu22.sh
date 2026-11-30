#!/bin/bash
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y --no-install-recommends python3-pip ca-certificates git build-essential libnuma-dev libssl-dev pkg-config
python3 -m pip install uv==0.13.5
mkdir -p /root/.cache
tar -xf /build-control/uv-cache-transfer-20261027.tar -C /root/.cache
export UV_PYTHON_INSTALL_DIR=/opt/python UV_CACHE_DIR=/root/.cache/uv
uv python install 3.12.15
uv venv /opt/venv --python 3.12.15 --seed
export PATH=/opt/venv/bin:/opt/maca/mxgpu_llvm/bin:/opt/maca/bin:/opt/maca/tools/cu-bridge/tools:/opt/maca/tools/cu-bridge/bin:$PATH
export MACA_PATH=/opt/maca CUCC_PATH=/opt/maca/tools/cu-bridge
export CUDA_PATH=/root/cu-bridge/CUDA_DIR CUCC_CMAKE_ENTRY=2
export LD_LIBRARY_PATH=/opt/maca/lib:/opt/maca/ompi/lib:/opt/maca/mxgpu_llvm/lib:/opt/maca/ucx/lib:/opt/mxdriver/lib
export UV_EXTRA_INDEX_URL=https://repos.metax-tech.com/r/maca-pypi/simple
export UV_INDEX_STRATEGY=unsafe-best-match MAX_JOBS=2 CMAKE_BUILD_PARALLEL_LEVEL=2
mkdir -p /root/build/plugin /root/build/vllm /root/wheels
tar -xf /build-control/plugin-7031727.tar.gz -C /root/build/plugin --strip-components=1
tar -xf /build-control/vllm-5df63a7.tar.gz -C /root/build/vllm --strip-components=1
uv pip install --python /opt/venv/bin/python 'torch==2.10.0+metax3.9.0.8' 'triton==3.6.0+metax3.9.0.8' 'cmake==3.26.3' ninja 'setuptools==79.0.1' 'setuptools-scm>=8' setuptools-rust 'pybind11>=2.13.1' packaging wheel build pyyaml pydantic regex
# The native mcoplib wheel is being built independently and will be installed later.
grep -v '^mcoplib==' /root/build/plugin/requirements/maca_private.txt > /root/build/vendor-requirements-pending-mcop.txt
uv pip install --python /opt/venv/bin/python -r /root/build/vendor-requirements-pending-mcop.txt -r /root/build/plugin/requirements/common.txt -r /root/build/plugin/requirements/build.txt
export SETUPTOOLS_SCM_PRETEND_VERSION=0.32.0
cd /root/build/vllm
python tools/use_existing_torch.py
VLLM_TARGET_DEVICE=empty python -m pip wheel --no-deps --no-build-isolation --wheel-dir /root/wheels .
uv pip install --python /opt/venv/bin/python /root/wheels/vllm-*.whl
cd /root/build/plugin
grep -qx 'mcoplib==0.4.14' requirements/maca_private.txt
cp -n requirements/maca_private.txt requirements/maca_private.txt.original
sed -i 's/^mcoplib==0.4.14$/mcoplib==0.4.15/' requirements/maca_private.txt
export USE_PRECOMPILED_KERNEL=1
python -m pip wheel --no-deps --no-build-isolation --wheel-dir /root/wheels .
uv pip install --python /opt/venv/bin/python --no-deps /root/wheels/vllm_metax-*.whl
python -m pip freeze > /root/build/runtime-environment-before-mcop.txt
