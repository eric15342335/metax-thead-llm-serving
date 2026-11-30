# Build with build-image.sh: it passes the source archives and commits, which are pinned there only.
ARG MACA_BASE=cr.metax-tech.com/public-library/maca@sha256:a4cd8337f3fd795eb75e3d0ff2090c566ff00cd329bf01df60b5b073cff25730
# The stage runtime takes mcoplib from: kernels compiles it; kernels-reused repacks it from MCOPLIB_IMAGE,
# an earlier image with mcoplib from the same commit (build-image.sh REUSE_MCOPLIB=1 checks its ID).
ARG KERNELS=kernels
ARG MCOPLIB_IMAGE=scratch
FROM ${MACA_BASE} AS foundation
ARG MCOPLIB_ARCHIVE
ENV DEBIAN_FRONTEND=noninteractive
# Huawei Cloud's Ubuntu mirror: 31.9 MB/s from this PC against 0.47 MB/s for the base image's Aliyun one (29 October).
RUN sed -i 's|http://mirrors.aliyun.com/ubuntu/|http://mirrors.huaweicloud.com/ubuntu/|' /etc/apt/sources.list && apt-get update && apt-get install -y --no-install-recommends python3-pip ca-certificates git build-essential libnuma-dev libssl-dev pkg-config
RUN python3 -m pip install uv==0.13.5
ENV UV_PYTHON_INSTALL_DIR=/opt/python UV_CACHE_DIR=/root/.cache/uv
RUN uv python install 3.12.15 && uv venv /opt/venv --python 3.12.15 --seed
ENV PATH=/opt/venv/bin:/opt/maca/mxgpu_llvm/bin:/opt/maca/bin:/opt/maca/tools/cu-bridge/tools:/opt/maca/tools/cu-bridge/bin:$PATH
ENV MACA_PATH=/opt/maca CUCC_PATH=/opt/maca/tools/cu-bridge CUDA_PATH=/root/cu-bridge/CUDA_DIR CUCC_CMAKE_ENTRY=2
ENV LD_LIBRARY_PATH=/opt/maca/lib:/opt/maca/ompi/lib:/opt/maca/mxgpu_llvm/lib:/opt/maca/ucx/lib
ENV CUCC_TARGETS=xcore1000,xcore1089,xcore1500,xcore1501
WORKDIR /root/build
# Only mcoplib here: its compile is the 12+ hour step, so a new vLLM or plugin archive must not invalidate it.
COPY ${MCOPLIB_ARCHIVE} /root/build/archives/
RUN mkdir -p /root/build/mcoplib /root/wheels && tar -xf "archives/${MCOPLIB_ARCHIVE}" -C mcoplib --strip-components=1

FROM foundation AS dependencies
ENV UV_EXTRA_INDEX_URL=https://repos.metax-tech.com/r/maca-pypi/simple UV_INDEX_STRATEGY=unsafe-best-match
RUN uv pip install --python /opt/venv/bin/python 'torch==2.10.0+metax3.9.0.8' 'triton==3.6.0+metax3.9.0.8' 'cmake==3.26.3' ninja 'setuptools==79.0.1' 'setuptools-scm>=8' 'pybind11>=2.13.1' packaging wheel build pyyaml pydantic regex

FROM dependencies AS kernels
# Parallel compile jobs: every CPU unless build-image.sh passes JOBS. Not capped in advance (user, 29 October).
ARG JOBS
RUN mkdir -p /root/build-tools && printf '#!/bin/sh\nexec /opt/venv/bin/ninja -j%s "$@"\n' "${JOBS:-$(nproc)}" > /root/build-tools/ninja && chmod +x /root/build-tools/ninja
ENV PATH=/root/build-tools:$PATH MAX_JOBS=$JOBS CMAKE_BUILD_PARALLEL_LEVEL=$JOBS
ENV BUILD_LMDEPLOY_SUBMODULE=OFF BUILD_SGLANG_SUBMODULE=ON BUILD_VLLM_SUBMODULE=ON BUILD_DEFAULT_OP_SUBMODULE=ON
RUN cd /root/build/mcoplib && python -m build --wheel --no-isolation --outdir /root/wheels && uv pip install --python /opt/venv/bin/python /root/wheels/mcoplib*.whl

# The 27 October image installed mcoplib from a wheel it does not keep: copy the files its RECORD lists
# (minus installer-written ones) and pack them into that wheel again.
FROM ${MCOPLIB_IMAGE} AS mcoplib-image
RUN /opt/venv/bin/python - <<'EOF'
import shutil
from importlib.metadata import distribution
from pathlib import Path

d = distribution("mcoplib")
site, out = Path(d.locate_file("")), Path("/root/mcoplib-unpacked")
launchers = {e.name for e in d.entry_points if e.group in ("console_scripts", "gui_scripts")}
for f in d.files or []:
    if f.parts[0] == "..":
        # Entry-point launchers in bin/: the installer writes them again from entry_points.txt.
        if f.name in launchers:
            continue
        raise SystemExit(f"mcoplib file outside site-packages, not repacked: {f}")
    if "__pycache__" in f.parts or (f.parent.name.endswith(".dist-info") and f.name in ("INSTALLER", "REQUESTED", "direct_url.json", "RECORD")):
        continue
    (out / f).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(site / f, out / f)
EOF
RUN mkdir -p /root/mcoplib-wheel && /opt/venv/bin/python -m wheel pack /root/mcoplib-unpacked --dest-dir /root/mcoplib-wheel

FROM dependencies AS kernels-reused
COPY --from=mcoplib-image /root/mcoplib-wheel/ /root/wheels/
RUN uv pip install --python /opt/venv/bin/python /root/wheels/mcoplib*.whl

FROM ${KERNELS} AS runtime
ARG PLUGIN_ARCHIVE
ARG VLLM_ARCHIVE
COPY ${PLUGIN_ARCHIVE} ${VLLM_ARCHIVE} /root/build/archives/
RUN mkdir -p /root/build/plugin /root/build/vllm && tar -xf "archives/${PLUGIN_ARCHIVE}" -C plugin --strip-components=1 && tar -xf "archives/${VLLM_ARCHIVE}" -C vllm --strip-components=1
# Plugin patches named by build-image.sh (git tracks them), applied in order; fuzz or a failed hunk stops the build.
ARG PLUGIN_PATCHES=""
COPY patches/ /root/build/patches/
RUN for p in ${PLUGIN_PATCHES}; do echo "patching plugin with $p" && patch --batch --forward --fuzz=0 --strip=1 --directory /root/build/plugin < "/root/build/$p" || exit 1; done
# Explicit experimental dependency override; retain both original requirements and real 0.4.15 metadata.
# The MetaX index line is dropped too: the vendor wheels come from wheelhouse/ (build-image.sh downloads
# and pins them), so uv does not download each whole wheel from the index just to read its metadata.
RUN python -c 'from pathlib import Path; p=Path("/root/build/plugin/requirements/maca_private.txt"); s=p.read_text(); assert s.count("mcoplib==0.4.14")==1; idx="--extra-index-url https://repos.metax-tech.com/r/maca-pypi/simple\n"; assert s.count(idx)==1; p.with_suffix(".txt.original").write_text(s); p.write_text(s.replace("mcoplib==0.4.14", "mcoplib==0.4.15").replace(idx, ""))'
# Bind-mounted, not copied: a COPY layer kept the 2.9 GB of wheels in the image after installing them.
RUN --mount=type=bind,source=wheelhouse,target=/root/wheelhouse uv pip install --python /opt/venv/bin/python -r /root/build/plugin/requirements/build.txt setuptools-rust && env -u UV_EXTRA_INDEX_URL uv pip install --python /opt/venv/bin/python --find-links /root/wheelhouse --find-links /root/wheels -r /root/build/plugin/requirements/maca.txt
ENV SETUPTOOLS_SCM_PRETEND_VERSION=0.32.0
RUN cd /root/build/vllm && python tools/use_existing_torch.py && VLLM_TARGET_DEVICE=empty python -m pip wheel --no-deps --no-build-isolation --wheel-dir /root/wheels . && uv pip install --python /opt/venv/bin/python /root/wheels/vllm-*.whl
ENV USE_PRECOMPILED_KERNEL=1
RUN cd /root/build/plugin && python -m pip wheel --no-deps --no-build-isolation --wheel-dir /root/wheels . && uv pip install --python /opt/venv/bin/python /root/wheels/vllm_metax-*.whl
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ARG MCOPLIB_COMMIT
ARG PLUGIN_COMMIT
ARG VLLM_COMMIT
LABEL org.opencontainers.image.title="Experimental MetaX vLLM 0.32 runtime" \
      metax.sdk="3.9.1.6" metax.mcoplib.source="${MCOPLIB_COMMIT}" \
      metax.plugin.source="${PLUGIN_COMMIT}" metax.plugin.patches="${PLUGIN_PATCHES}" \
      metax.vllm.source="${VLLM_COMMIT}" \
      metax.compatibility="mcoplib0.4.15 override; C550 GPU execution unvalidated"
CMD ["/bin/bash"]
