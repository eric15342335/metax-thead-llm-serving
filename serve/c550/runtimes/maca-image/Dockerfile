# syntax=docker/dockerfile:1
#
# Refresh any MetaX MACA image: Ubuntu updates, every non-vendor Python package
# upgraded as far as the dependency graph allows, a MetaX-enabled nvtop, and
# optionally an SGLang branch installed over the vendor's own build.
#
# Nothing MetaX compiled is replaced. safe_upgrade.py decides what may move and
# why; the build writes its evidence to /sgl-workspace inside the image.
#
# Driven by refresh.ps1; see README.md for the arguments and for what it does not do.
#
ARG BASE_IMAGE

# nvtop needs cmake and a compiler, which have no business in the shipped image, so
# it is built against the same MACA headers in a stage that is then thrown away.
FROM ${BASE_IMAGE} AS nvtop-builder

ARG NVTOP_REPO=https://github.com/Syllo/nvtop.git
# The commit this workspace has built and run on C550 hosts; a branch tip is a
# moving snapshot (docs/nvtop-metax.md).
ARG NVTOP_COMMIT=71094a9f7dfbfe7cbe9faebfdf055e580a034283

RUN set -eux; \
    apt-get update; \
    apt-get install -y --no-upgrade --no-remove \
        git cmake build-essential libncurses-dev libncursesw5-dev \
        libdrm-dev libsystemd-dev; \
    git init /nvtop-src; \
    git -C /nvtop-src remote add origin "${NVTOP_REPO}"; \
    git -C /nvtop-src fetch --depth 1 origin "${NVTOP_COMMIT}"; \
    git -C /nvtop-src checkout FETCH_HEAD; \
    cmake -S /nvtop-src -B /nvtop-build -DMETAX_SUPPORT=ON; \
    cmake --build /nvtop-build -j"$(nproc)"; \
    /nvtop-build/src/nvtop --version


FROM ${BASE_IMAGE} AS runtime

ARG SGLANG_REPO=https://github.com/MetaX-MACA/sglang.git
ARG SGLANG_BRANCH=release/v0.5.21
ARG SGLANG_SRC=/sgl-workspace/sglang-src

ENV SGLANG_BUILD_RUST_EXTS=none \
    SGLANG_RUST_BUILD_MODE=never \
    SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python

WORKDIR /sgl-workspace

# Ubuntu updates only. The MACA SDK packages are held: the image's apt sources carry
# no MetaX repository, and a hold keeps a dependency from pulling one in anyway.
RUN set -eux; \
    dpkg-query -W -f='${Package}\n' | grep -iE '^(maca|mx)' | sort > /sgl-workspace/maca-held.txt; \
    xargs -r apt-mark hold < /sgl-workspace/maca-held.txt; \
    dpkg-query -W -f='${Package} ${Version}\n' | sort > /sgl-workspace/apt-before.txt; \
    apt-get update; \
    apt-get upgrade -y --no-remove -o Dpkg::Options::=--force-confold; \
    dpkg-query -W -f='${Package} ${Version}\n' | sort > /sgl-workspace/apt-after.txt; \
    diff /sgl-workspace/apt-before.txt /sgl-workspace/apt-after.txt > /sgl-workspace/apt-changed.txt \
        || true; \
    apt-get clean; \
    rm -rf /var/lib/apt/lists/*

# The base image has no git, so BuildKit clones the branch on the builder side.
ADD --keep-git-dir=true ${SGLANG_REPO}#${SGLANG_BRANCH} ${SGLANG_SRC}

# conda is on PATH only in a login shell, which RUN does not use. --no-deps keeps pip
# from resolving the vendor wheels away; safe_upgrade.py then does the resolving.
RUN /opt/conda/bin/pip install --no-cache-dir --no-build-isolation --no-deps -e ${SGLANG_SRC}/python

COPY safe_upgrade.py /sgl-workspace/safe_upgrade.py

RUN set -eux; \
    /opt/conda/bin/pip list --format=freeze > /sgl-workspace/pip-before.txt; \
    /opt/conda/bin/python /sgl-workspace/safe_upgrade.py classify > /sgl-workspace/pip-pinned.txt; \
    /opt/conda/bin/python /sgl-workspace/safe_upgrade.py upgrade \
        --constraints /sgl-workspace/pip-constraints.txt; \
    /opt/conda/bin/pip list --format=freeze > /sgl-workspace/pip-after.txt; \
    diff /sgl-workspace/pip-before.txt /sgl-workspace/pip-after.txt > /sgl-workspace/pip-changed.txt \
        || true

# nvtop last, so a change here does not rebuild the apt and pip layers above.
COPY --from=nvtop-builder /nvtop-build/src/nvtop /usr/local/bin/nvtop

RUN set -eux; \
    apt-get update; \
    apt-get install -y --no-upgrade --no-remove libncursesw6 libdrm2 libsystemd0; \
    apt-get clean; \
    rm -rf /var/lib/apt/lists/*; \
    nvtop --version
