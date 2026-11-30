#!/bin/bash
set -euo pipefail
export MAX_JOBS=12 CMAKE_BUILD_PARALLEL_LEVEL=12
export UV_EXTRA_INDEX_URL=https://repos.metax-tech.com/r/maca-pypi/simple
export UV_INDEX_STRATEGY=unsafe-best-match
uv pip install --python /opt/venv/bin/python 'torch==2.10.0+metax3.9.0.8' 'triton==3.6.0+metax3.9.0.8' 'cmake==3.26.3' ninja 'setuptools==79.0.1' 'setuptools-scm>=8' 'pybind11>=2.13.1' packaging wheel build pyyaml pydantic regex
mkdir -p /root/build-tools
printf '#!/bin/sh\nexec /opt/venv/bin/ninja -j12 "$@"\n' > /root/build-tools/ninja
chmod +x /root/build-tools/ninja
export PATH=/root/build-tools:$PATH
export BUILD_LMDEPLOY_SUBMODULE=OFF BUILD_SGLANG_SUBMODULE=ON
export BUILD_VLLM_SUBMODULE=ON BUILD_DEFAULT_OP_SUBMODULE=ON
cd /root/build/mcoplib
python -m build --wheel --no-isolation --outdir /root/wheels
uv pip install --python /opt/venv/bin/python /root/wheels/mcoplib*.whl
python -m pip freeze > /root/build/kernel-environment.txt
