#!/bin/bash
set -euo pipefail
export UV_EXTRA_INDEX_URL=https://repos.metax-tech.com/r/maca-pypi/simple
export UV_INDEX_STRATEGY=unsafe-best-match
cd /root/build/plugin
grep -qx 'mcoplib==0.4.14' requirements/maca_private.txt
cp -n requirements/maca_private.txt requirements/maca_private.txt.original
sed -i 's/^mcoplib==0.4.14$/mcoplib==0.4.15/' requirements/maca_private.txt
uv pip install --python /opt/venv/bin/python -r requirements/build.txt setuptools-rust
uv pip install --python /opt/venv/bin/python -r requirements/maca.txt
export SETUPTOOLS_SCM_PRETEND_VERSION=0.32.0
cd /root/build/vllm
python use_existing_pytorch.py
VLLM_TARGET_DEVICE=empty python -m pip wheel --no-deps --no-build-isolation --wheel-dir /root/wheels .
uv pip install --python /opt/venv/bin/python /root/wheels/vllm-*.whl
export USE_PRECOMPILED_KERNEL=1
cd /root/build/plugin
python -m pip wheel --no-deps --no-build-isolation --wheel-dir /root/wheels .
uv pip install --python /opt/venv/bin/python /root/wheels/vllm_metax-*.whl
python -m pip freeze > /root/build/runtime-environment.txt
python -m pip check
