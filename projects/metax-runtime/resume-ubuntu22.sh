#!/bin/bash
set -euo pipefail
export UV_PYTHON_INSTALL_DIR=/opt/python UV_CACHE_DIR=/root/.cache/uv
export PATH=/opt/venv/bin:/opt/maca/mxgpu_llvm/bin:/opt/maca/bin:/opt/maca/tools/cu-bridge/tools:/opt/maca/tools/cu-bridge/bin:$PATH
export MACA_PATH=/opt/maca CUCC_PATH=/opt/maca/tools/cu-bridge
export CUDA_PATH=/root/cu-bridge/CUDA_DIR CUCC_CMAKE_ENTRY=2
export LD_LIBRARY_PATH=/opt/maca/lib:/opt/maca/ompi/lib:/opt/maca/mxgpu_llvm/lib:/opt/maca/ucx/lib:/opt/mxdriver/lib
export UV_EXTRA_INDEX_URL=https://repos.metax-tech.com/r/maca-pypi/simple
export UV_INDEX_STRATEGY=unsafe-best-match MAX_JOBS=2 CMAKE_BUILD_PARALLEL_LEVEL=2
export SETUPTOOLS_SCM_PRETEND_VERSION=0.32.0
export USE_PRECOMPILED_KERNEL=1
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
