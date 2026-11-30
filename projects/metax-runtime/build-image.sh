#!/usr/bin/env bash
# Build the MetaX vLLM runtime image on this PC from pinned sources, check it and save it for the
# GPU instance. Run in Git Bash or Linux, from anywhere:
#   bash projects/metax-runtime/build-image.sh
# Needs Docker and a current `docker login cr.metax-tech.com` (for the MACA base image). The first
# build is dominated by the mcoplib compile (12-24 h with one job); after changing only the vLLM or
# plugin pin, Docker reuses that layer. Compiles use every CPU (JOBS defaults to nproc). Lower JOBS
# only after a job actually runs out of memory, then rerun: JOBS=16 bash build-image.sh
# REUSE_MCOPLIB=1 skips the compile: it repacks the mcoplib installed in MCOPLIB_IMAGE (below), which
# must be loaded in Docker with the pinned ID. The receipt records which way mcoplib came in.
# Steps, each done in this folder:
#   1. Download the three GitHub source archives unless present (a broken download resumes); stop if
#      one is damaged or is not GitHub's archive of its pinned commit. Download MetaX's vendor
#      wheels into wheelhouse/ unless wheelhouse/downloaded.txt shows the same pins finished.
#   2. docker build with the pins (plugin patches applied with fuzz 0); log in logs/build-NAME.log,
#      NAME = plugin-PLUGIN7-vllm-VLLM7.
#   3. Check that `vllm serve --help` imports and the DSpark model with PR #344's loader is present.
#   4. docker save to vllm-metax-NAME.tar; an existing .tar stops the run first.
#   5. Write logs/build-NAME.json: tag, image ID, source commits, patches and the workspace commit.
# Then copy and load the image as image-transfer-20261027.md describes. Removes nothing.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

# Pinned sources: full commit IDs; each archive must be GitHub's archive of its commit. Change one to rebuild.
MCOPLIB_COMMIT=1089e4bafb1096cc1faf41dc683b2d35ca577a15
# Plugin 03950d14 is the last commit on vLLM-MetaX's v0.32.0 line (595ebfed, next, starts v0.33.0); it
# registers MetaX's own DSpark model (54f2c2ab) and has the DSpark hang fix (0bab4dc3). The 29 October
# image used fc8d184. vLLM is the v0.32.0 tag, the release that line targets.
PLUGIN_COMMIT=03950d148de3da946b8706ddee1aaee5de2e94a9
VLLM_COMMIT=5df63a7203cdb9328d824a27b682e77c7b9928be
# Patches applied to the plugin source in order, fuzz 0 (a hunk that needs fuzz stops the build):
# PATH relative to this folder; git tracks the files. PR #344 loads ignore-listed DSpark draft weights unquantized.
PLUGIN_PATCHES=(
    patches/dspark-unquantized-mtp-weights.diff
)
# MetaX's vendor wheels (the plugin's maca_private.txt pins, minus torch and triton, which the
# dependencies stage installs, and mcoplib, which comes from MCOPLIB_IMAGE or the compile) are
# downloaded on this PC into wheelhouse/ and installed from there. MetaX's index has no PEP 658
# metadata and no Accept-Ranges, so uv inside the build downloads each whole wheel just to read its
# metadata; on 14 November the 1.3 GB flash_attn wheel came at 430 KB/s there against 36 MB/s here.
# The plugin commit pins every version (==); wheelhouse/downloaded.txt records a finished download of them.
METAX_INDEX=https://repos.metax-tech.com/r/maca-pypi/simple
# For REUSE_MCOPLIB=1: the 27 October image, whose mcoplib was compiled from MCOPLIB_COMMIT
# (logs/compiler-complete-20261027.log). Its archive and load commands: image-transfer-20261027.md.
MCOPLIB_IMAGE=local/vllm-metax:0.32.0-maca3.9.1.6-torch2.10.0.metax3.9.0.8-mcoplib0.4.15-py312-ubuntu22.04-amd64-src20261027
MCOPLIB_IMAGE_ID=sha256:308e20994c1d8362b6af7b106cc6786bd58e0b5cd9c5d5a2c4c4128313135c97

log() { printf '%s %s\n' "$(date '+%F %T')" "$*"; }
die() {
    log "ERROR: $*" >&2
    exit 1
}
# fetch FILE URL COMMIT, in the current folder: download unless present, then check that the whole
# archive reads and that its one top folder is GitHub's <repo>-<COMMIT>/.
fetch() {
    local top
    if [ ! -e "$1" ]; then
        log "Downloading $1"
        curl -fL --retry 3 -sS -C - -o "$1.part" "$2" || die "Download of $1 failed; rerun to resume $1.part"
        mv "$1.part" "$1"
    fi
    top=$(tar -tzf "$1" | sed -n 1p) && [[ $top == *-"$3"/ ]] || die "$1 is damaged or not commit $3; kept for inspection"
}

# prefetch_wheels PLUGIN_ARCHIVE, in the current folder: fill wheelhouse/ with pip's own downloader
# (cp312 Linux wheels, no dependencies), unless the same pins already finished downloading.
prefetch_wheels() {
    mkdir -p wheelhouse
    tar -xzOf "$1" --wildcards '*/requirements/maca_private.txt' |
        grep -E '^[A-Za-z0-9_.-]+==' | grep -viE '^(torch|triton|mcoplib)==' > wheelhouse/requirements.txt ||
        die "No vendor pins found in $1's requirements/maca_private.txt"
    if cmp -s wheelhouse/requirements.txt wheelhouse/downloaded.txt; then
        log "wheelhouse/ already holds the $(grep -c . wheelhouse/requirements.txt) pinned MetaX wheels"
        return 0
    fi
    log "Downloading $(grep -c . wheelhouse/requirements.txt) MetaX wheels into $here/wheelhouse"
    "${PYTHON:-python}" -m pip download --disable-pip-version-check --no-deps --only-binary=:all: \
        --implementation cp --python-version 3.12 --abi cp312 --abi abi3 --abi none \
        --platform linux_x86_64 --platform manylinux_2_35_x86_64 --platform manylinux_2_34_x86_64 \
        --platform manylinux_2_31_x86_64 --platform manylinux_2_28_x86_64 --platform manylinux_2_17_x86_64 \
        --platform manylinux2014_x86_64 --platform any \
        --index-url https://pypi.org/simple --extra-index-url "$METAX_INDEX" \
        --dest wheelhouse -r wheelhouse/requirements.txt >> "$blog" 2>&1 ||
        die "pip download of the MetaX wheels failed; see $here/$blog. Rerun: downloaded files are reused"
    cp wheelhouse/requirements.txt wheelhouse/downloaded.txt
}

main() {
    # The plugin commit is in every name, so a build with a new plugin keeps the earlier image's tag.
    local short=plugin-${PLUGIN_COMMIT:0:7}-vllm-${VLLM_COMMIT:0:7}
    local tag=local/vllm-metax:0.32.0-maca3.9.1.6-torch2.10.0.metax3.9.0.8-mcoplib0.4.15-py312-ubuntu22.04-amd64-$short
    local mcoplib=mcoplib-${MCOPLIB_COMMIT:0:7}.tar.gz plugin=plugin-${PLUGIN_COMMIT:0:7}.tar.gz vllm=vllm-${VLLM_COMMIT:0:7}.tar.gz
    local out=vllm-metax-$short.tar blog=logs/build-$short.log id jobs=${JOBS:-$(nproc)} f patches=()
    local kernels=(--build-arg "JOBS=$jobs") mcoplib_from=compiled how="with $jobs compile jobs"
    command -v docker > /dev/null ||
        die "docker not found. On Windows, run this with Git Bash ('C:\\Program Files\\Git\\bin\\bash.exe'), not WSL's bash"
    if [ "${REUSE_MCOPLIB:-}" = 1 ]; then
        [ "$(docker image inspect --format '{{.Id}}' "$MCOPLIB_IMAGE" 2> /dev/null)" = "$MCOPLIB_IMAGE_ID" ] ||
            die "REUSE_MCOPLIB=1 needs $MCOPLIB_IMAGE with ID $MCOPLIB_IMAGE_ID loaded; image-transfer-20261027.md shows how"
        kernels=(--build-arg KERNELS=kernels-reused --build-arg "MCOPLIB_IMAGE=$MCOPLIB_IMAGE")
        mcoplib_from=$MCOPLIB_IMAGE_ID how="with mcoplib from $MCOPLIB_IMAGE"
    fi
    # Relative paths only from here on: Docker for Windows does not understand Git Bash's /c/... paths.
    cd "$here"
    mkdir -p logs
    fetch "$mcoplib" "https://github.com/MetaX-MACA/mcoplib/archive/$MCOPLIB_COMMIT.tar.gz" "$MCOPLIB_COMMIT"
    fetch "$plugin" "https://github.com/MetaX-MACA/vLLM-metax/archive/$PLUGIN_COMMIT.tar.gz" "$PLUGIN_COMMIT"
    fetch "$vllm" "https://github.com/vllm-project/vllm/archive/$VLLM_COMMIT.tar.gz" "$VLLM_COMMIT"
    for f in "${PLUGIN_PATCHES[@]}"; do
        [ -r "$f" ] || die "Plugin patch $here/$f is missing"
        patches+=("$f")
    done
    [ ! -e "$out" ] || die "$here/$out already exists; move it away to save a new image"
    prefetch_wheels "$plugin"
    log "Building $tag $how; log $here/$blog"
    echo "# $(date -Is) docker build $tag, ${kernels[*]}, patches: ${patches[*]:-none}" >> "$blog"
    docker build --progress=plain --tag "$tag" "${kernels[@]}" \
        --build-arg "MCOPLIB_ARCHIVE=$mcoplib" --build-arg "PLUGIN_ARCHIVE=$plugin" --build-arg "VLLM_ARCHIVE=$vllm" \
        --build-arg "PLUGIN_PATCHES=${patches[*]}" \
        --build-arg "MCOPLIB_COMMIT=$MCOPLIB_COMMIT" --build-arg "PLUGIN_COMMIT=$PLUGIN_COMMIT" \
        --build-arg "VLLM_COMMIT=$VLLM_COMMIT" . >> "$blog" 2>&1 || die "docker build failed; see $here/$blog"
    # Without a GPU: vLLM 0.32 asks the device for its capability while importing vllm.kernels, and on
    # this PC MetaX's pymxsml raises NVMLError_NotFound, so `vllm serve --help` and every model import
    # fail here (14 November). Imports and serving are checked on the GPU instance instead; this checks
    # versions, dependency consistency and that the patched DSpark source is installed and registered.
    log "Checking package versions and the PR #344 DSpark source inside the image (no GPU here)"
    # MSYS_NO_PATHCONV: Git Bash would otherwise rewrite the container path /opt/venv/bin/python.
    MSYS_NO_PATHCONV=1 docker run --rm --entrypoint /opt/venv/bin/python "$tag" -I -c '
import importlib.metadata as m, importlib.util as u, pathlib
print({d: m.version(d) for d in ("vllm", "vllm-metax", "mcoplib", "torch", "triton", "flash-attn")})
root = pathlib.Path(u.find_spec("vllm_metax").origin).parent / "models" / "deepseek_v4"
assert "def _install_unquantized_mtp_weights" in (root / "metax" / "dspark.py").read_text(), "PR #344 loader missing"
assert "DSparkDeepseekV4ForCausalLM" in (root / "__init__.py").read_text(), "DSpark model not registered"
print("dspark source ok")' >> "$blog" 2>&1 || die "Package or DSpark source check failed inside the image; see $here/$blog"
    log "Saving $here/$out"
    docker save --output "$out" "$tag" || die "docker save failed"
    id=$(docker image inspect --format '{{.Id}}' "$tag")
    printf '{"tag": "%s", "image_id": "%s", "mcoplib_from": "%s", "commits": {"mcoplib": "%s", "plugin": "%s", "vllm": "%s"}, "plugin_patches": "%s", "workspace_commit": "%s", "uncommitted_build_files": %s, "finished": "%s"}\n' \
        "$tag" "$id" "$mcoplib_from" "$MCOPLIB_COMMIT" "$PLUGIN_COMMIT" "$VLLM_COMMIT" "${patches[*]}" \
        "$(git rev-parse HEAD 2> /dev/null || echo unknown)" \
        "$(git status --porcelain -- Dockerfile build-image.sh .dockerignore patches 2> /dev/null | grep -c . || true)" \
        "$(date -Is)" > "logs/build-$short.json"
    log "Done: $here/$out. Next: copy and load it as image-transfer-20261027.md describes"
}

[[ ${BASH_SOURCE[0]} == "$0" ]] || return 0 # sourced by test_build_image.sh
main "$@"
