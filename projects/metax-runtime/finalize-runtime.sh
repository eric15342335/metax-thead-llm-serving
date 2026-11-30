#!/bin/bash
set -euo pipefail
export PATH=/opt/venv/bin:/opt/maca/mxgpu_llvm/bin:/opt/maca/bin:/opt/maca/tools/cu-bridge/tools:/opt/maca/tools/cu-bridge/bin:$PATH
export MACA_PATH=/opt/maca CUCC_PATH=/opt/maca/tools/cu-bridge
export CUDA_PATH=/root/cu-bridge/CUDA_DIR CUCC_CMAKE_ENTRY=2
export LD_LIBRARY_PATH=/opt/maca/lib:/opt/maca/ompi/lib:/opt/maca/mxgpu_llvm/lib:/opt/maca/ucx/lib:/opt/mxdriver/lib
export UV_EXTRA_INDEX_URL=https://repos.metax-tech.com/r/maca-pypi/simple
export UV_INDEX_STRATEGY=unsafe-best-match USE_PRECOMPILED_KERNEL=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
uv pip install --python /opt/venv/bin/python --no-deps /build-control/native-wheels-20261027/mcoplib*.whl
uv pip install --python /opt/venv/bin/python -r /root/build/plugin/requirements/maca.txt
python -m pip check
cp /build-control/check_runtime.py /root/check_runtime.py
python /root/check_runtime.py | tee /root/runtime-check.json
python -m pip freeze > /root/runtime-environment.txt
