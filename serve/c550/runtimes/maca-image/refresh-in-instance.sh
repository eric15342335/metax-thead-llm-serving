#!/usr/bin/env bash
# Refresh a MetaX MACA image from inside a running platform instance, so the result
# can be saved as a new image without uploading anything.
#
# Same steps as the Dockerfile that refresh.ps1 drives: Ubuntu updates with the MACA
# packages held, an optional SGLang branch over the vendor's build, every non-vendor
# Python package upgraded as far as the pins allow, and a MetaX-enabled nvtop. The
# build toolchain is purged afterwards, which is what the Dockerfile's throwaway
# stage achieves.
#
#   scp safe_upgrade.py refresh-in-instance.sh root@<instance>:/root/maca-refresh/
#   bash /root/maca-refresh/refresh-in-instance.sh [--sglang-branch release/v0.5.21]
#
# Instances reach mirrors.aliyun.com and codeload.github.com directly, but github.com
# itself times out, so the sources arrive as tarballs rather than clones. Unpack the
# SGLang tree at $WORKSPACE/sglang-src beforehand to skip its download altogether.
#
# Then save the instance as an image in the platform's panel. Nothing here deletes
# user data: it removes only apt lists, package caches and its own build directories.
set -euo pipefail

SGLANG_REPO=${SGLANG_REPO:-https://codeload.github.com/MetaX-MACA/sglang}
SGLANG_BRANCH=${SGLANG_BRANCH:-release/v0.5.21}
NVTOP_REPO=${NVTOP_REPO:-https://codeload.github.com/Syllo/nvtop}
# The commit this workspace has built and run on C550 hosts (docs/runbooks/nvtop-metax.md).
NVTOP_COMMIT=${NVTOP_COMMIT:-71094a9f7dfbfe7cbe9faebfdf055e580a034283}
WORKSPACE=${WORKSPACE:-/root/maca-refresh}
PIP=${PIP:-/opt/conda/bin/pip}
PYTHON=${PYTHON:-/opt/conda/bin/python}

while [ $# -gt 0 ]; do
    case $1 in
        --sglang-branch) SGLANG_BRANCH=$2; shift 2 ;;
        --no-sglang) SGLANG_BRANCH=''; shift ;;
        --help) sed -n '2,15s/^# \{0,1\}//p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

mkdir -p "$WORKSPACE"
export DEBIAN_FRONTEND=noninteractive
BUILD_PACKAGES="cmake build-essential libncurses-dev libncursesw5-dev libdrm-dev libsystemd-dev"
RUNTIME_PACKAGES="libncursesw6 libdrm2 libsystemd0"

step() { printf '\n=== %s %s\n' "$(date '+%H:%M:%S')" "$*"; }

step 'holding the MACA packages'
dpkg-query -W -f='${Package}\n' | grep -iE '^(maca|mx)' | sort > "$WORKSPACE/maca-held.txt"
xargs -r apt-mark hold < "$WORKSPACE/maca-held.txt"
printf 'held %s MACA packages\n' "$(wc -l < "$WORKSPACE/maca-held.txt")"

step 'Ubuntu updates'
dpkg-query -W -f='${Package} ${Version}\n' | sort > "$WORKSPACE/apt-before.txt"
apt-get update
apt-get upgrade -y --no-remove -o Dpkg::Options::=--force-confold
dpkg-query -W -f='${Package} ${Version}\n' | sort > "$WORKSPACE/apt-after.txt"
diff "$WORKSPACE/apt-before.txt" "$WORKSPACE/apt-after.txt" > "$WORKSPACE/apt-changed.txt" || true

step 'installing the build toolchain, recording what was new'
dpkg-query -W -f='${Package}\n' | sort > "$WORKSPACE/.pkgs-before-build"
apt-get install -y --no-upgrade --no-remove $BUILD_PACKAGES $RUNTIME_PACKAGES
dpkg-query -W -f='${Package}\n' | sort > "$WORKSPACE/.pkgs-after-build"

if [ -n "$SGLANG_BRANCH" ]; then
    step "installing SGLang $SGLANG_BRANCH over the vendor build"
    if [ -f "$WORKSPACE/sglang-src/python/pyproject.toml" ]; then
        echo "using the source already staged in $WORKSPACE/sglang-src"
    else
        rm -rf "$WORKSPACE/sglang-src"
        mkdir -p "$WORKSPACE/sglang-src"
        wget -qO- "$SGLANG_REPO/tar.gz/refs/heads/$SGLANG_BRANCH" \
            | tar -xz -C "$WORKSPACE/sglang-src" --strip-components=1
    fi
    # --no-deps keeps pip from resolving the vendor's MACA wheels away; safe_upgrade.py
    # does the resolving afterwards, with the pins in front of it. The tarball carries no
    # .git, so setuptools_scm would fall back to 0.0.0.dev0 without the version spelled out.
    SETUPTOOLS_SCM_PRETEND_VERSION=${SGLANG_BRANCH##*/v} \
        "$PIP" install --no-cache-dir --no-build-isolation --no-deps -e "$WORKSPACE/sglang-src/python"
fi

step 'upgrading the Python packages the pins allow'
"$PIP" list --format=freeze > "$WORKSPACE/pip-before.txt"
"$PYTHON" "$WORKSPACE/safe_upgrade.py" classify > "$WORKSPACE/pip-pinned.txt"
"$PYTHON" "$WORKSPACE/safe_upgrade.py" upgrade --constraints "$WORKSPACE/pip-constraints.txt"
"$PIP" list --format=freeze > "$WORKSPACE/pip-after.txt"
diff "$WORKSPACE/pip-before.txt" "$WORKSPACE/pip-after.txt" > "$WORKSPACE/pip-changed.txt" || true

step 'building nvtop against the MACA headers'
rm -rf /tmp/nvtop-src /tmp/nvtop-build
mkdir -p /tmp/nvtop-src
wget -qO- "$NVTOP_REPO/tar.gz/$NVTOP_COMMIT" | tar -xz -C /tmp/nvtop-src --strip-components=1
cmake -S /tmp/nvtop-src -B /tmp/nvtop-build -DMETAX_SUPPORT=ON
cmake --build /tmp/nvtop-build -j"$(nproc)"
install -m 0755 /tmp/nvtop-build/src/nvtop /usr/local/bin/nvtop
/usr/local/bin/nvtop --version

step 'removing the build toolchain this script installed'
comm -13 "$WORKSPACE/.pkgs-before-build" "$WORKSPACE/.pkgs-after-build" > "$WORKSPACE/.pkgs-added"
KEEP=" $RUNTIME_PACKAGES "
PURGE=''
while read -r package; do
    case $KEEP in *" $package "*) continue ;; esac
    PURGE="$PURGE $package"
done < "$WORKSPACE/.pkgs-added"
if [ -n "$PURGE" ]; then
    printf 'purging:%s\n' "$PURGE"
    apt-get purge -y $PURGE
    apt-get autoremove -y
fi
rm -rf /tmp/nvtop-src /tmp/nvtop-build "$WORKSPACE/.pkgs-before-build" \
    "$WORKSPACE/.pkgs-after-build" "$WORKSPACE/.pkgs-added"

step 'clearing the caches this build filled'
apt-get clean
rm -rf /var/lib/apt/lists/*
"$PIP" cache purge || true
find "$WORKSPACE/sglang-src" -name __pycache__ -type d -prune -exec rm -rf {} + 2>/dev/null || true

step 'result'
/usr/local/bin/nvtop --version
"$PYTHON" -c 'import sglang; print("sglang", sglang.__version__)' || true
printf 'apt changes: %s lines\npip changes: %s lines\n' \
    "$(wc -l < "$WORKSPACE/apt-changed.txt")" "$(wc -l < "$WORKSPACE/pip-changed.txt")"
printf '\nEvidence left in %s: apt-before/after/changed.txt, pip-before/after/changed.txt,\n' "$WORKSPACE"
printf 'pip-pinned.txt, maca-held.txt. Save the instance as an image now.\n'
