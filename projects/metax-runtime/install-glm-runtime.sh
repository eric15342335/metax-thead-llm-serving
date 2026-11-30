#!/usr/bin/env bash
# Install the GLM-5.3-Flash vLLM runtime on a stock MetaX C550 instance (Ubuntu 22.04, MACA 3.8.2.6,
# torch 2.10.0+metax3.8.2.2 in /opt/conda). One command, as root, safe to rerun:
#   bash /root/deepseek-w8a8/scripts/install-glm-runtime.sh
# Builds Foretoken's patched vLLM 0.30 / vLLM-MetaX pair into an isolated venv at PREFIX; /opt/conda
# and the vLLM 0.28 install that DeepSeek uses stay unchanged. Steps follow Foretoken's
# deploy/inference-engines/vllm-metax/install.sh at the pinned revision, plus: environment checks,
# kept source archives checked against their pinned revisions, an exact mcoplib pin, reuse of built wheels, validation,
# a lock file and a manifest (PREFIX/VALIDATED.json). A validated PREFIX is checked and reused; an
# unvalidated one is renamed aside to PREFIX.failed-STAMP, never deleted. dsctl.sh runs the result
# when a profile sets RUNTIME=PREFIX.
# Settings: PREFIX=/root/glm53-runtime CACHE=/root/glm53-cache JOBS=$(nproc)
#   GITHUB_MIRROR=https://github.com  UV_DEFAULT_INDEX (default: /opt/conda pip's index-url)
#   MODEL_DIR (checkpoint whose config is parsed; default: the T-Head GLM folder)
set -Eeuo pipefail # -E: the ERR trap also reports failures inside functions
shopt -s inherit_errexit # a failure inside $(...) stops the script too

PREFIX=${PREFIX:-/root/glm53-runtime}
CACHE=${CACHE:-/root/glm53-cache}
JOBS=${JOBS:-$(nproc)}
GITHUB_MIRROR=${GITHUB_MIRROR:-https://github.com}
MODEL_DIR=${MODEL_DIR:-}
SDK_PY=/opt/conda/bin/python
MACA_PATH=${MACA_PATH:-/opt/maca}
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# Default checkpoint: under MODEL_STORE from server.env, which bootstrap.sh puts next to dsctl.sh.
if [ -z "$MODEL_DIR" ] && [ -r "$here/../server.env" ]; then
    MODEL_DIR=$(. "$here/../server.env" && echo "$MODEL_STORE/glm-5.3-flash-w8a8-int8")
fi

# Pins. Foretoken's source-environment.json names the vLLM and vLLM-MetaX revisions and patch order.
FORETOKEN_REPO=shiweijiezero/foretoken
FORETOKEN_REV=13d6c123a1b39a30717433d2516e66f7c7a33f45
UV_VERSION=0.12.22 # the uv image Foretoken's Dockerfile uses
OS_VERSION=22.04
MACA_VERSION=3.8.2.6
KMD_VERSION=3.8.30
TORCH_VERSION=2.10.0+metax3.8.2.2
# The plugin asks for mcoplib>=0.4.11; newer builds target MACA 3.9 and its operator ABI.
PINS=("mcoplib==0.4.13+gcdc10b7.maca3.8.2.6.torch2.10" "torch==$TORCH_VERSION")
METAX_INDEX=https://repos.metax-tech.com/r/maca-pypi/simple
GLM_ARCH=Glm5NextForConditionalGeneration

log() { printf '%s %s\n' "$(date '+%F %T')" "$*"; }
die() { log "ERROR: $*" >&2; exit 1; }
step() { STEP=$1; log "== $1"; }

# Everything that decides whether a built wheel or a validated runtime fits this instance.
preflight() {
    local v
    . /etc/os-release
    [ "$(uname -m)" = x86_64 ] || die "Needs x86_64, found $(uname -m)"
    [ "${VERSION_ID:-}" = "$OS_VERSION" ] || die "Needs Ubuntu $OS_VERSION, found ${PRETTY_NAME:-unknown}"
    for v in curl patch tar gcc g++ make sha256sum flock mx-smi; do
        command -v "$v" > /dev/null || die "Missing $v; add it to lib/server-packages.sh, do not work around it"
    done
    [ -x "$SDK_PY" ] || die "Missing $SDK_PY (the stock image's SDK Python)"
    GLIBC=$(getconf GNU_LIBC_VERSION)
    GLIBC=${GLIBC##* }
    v=$(mx-smi)
    MACA=$(grep -oE 'MACA Version: [0-9.]+' <<< "$v" | grep -oE '[0-9.]+$' || true)
    KMD=$(grep -oE 'Kernel Mode Driver Version: [0-9.]+' <<< "$v" | grep -oE '[0-9.]+$' || true)
    GPUS=$(mx-smi -L | grep -c '^GPU#' || true)
    [ "$MACA" = "$MACA_VERSION" ] || die "Needs MACA $MACA_VERSION, found '${MACA:-none}'. Use the stock image that ran DeepSeek; no SDK or driver changes"
    [ "$KMD" = "$KMD_VERSION" ] || die "Needs kernel-mode driver $KMD_VERSION, found '${KMD:-none}'; no driver changes"
    read -r PYVER TORCH AUDIO < <("$SDK_PY" -I -c 'import sys, importlib.metadata as m, torchaudio
print("%d.%d" % sys.version_info[:2], m.version("torch"), m.version("torchaudio"))') ||
        die "$SDK_PY cannot import torchaudio or lacks torch; this is not the stock SDK image"
    [ "$PYVER" = 3.10 ] || die "Needs Python 3.10 in $SDK_PY, found $PYVER"
    [ "$TORCH" = "$TORCH_VERSION" ] || die "Needs torch $TORCH_VERSION in $SDK_PY, found $TORCH"
    FINGERPRINT="arch=x86_64 os=$OS_VERSION glibc=$GLIBC python=cp310 maca=$MACA kmd=$KMD torch=$TORCH torchaudio=$AUDIO foretoken=$FORETOKEN_REV uv=$UV_VERSION"
    FP_ID=$(printf '%s' "$FINGERPRINT" | sha256sum | cut -c1-16)
    log "Environment OK: $FINGERPRINT, $GPUS GPUs, $(nproc) CPUs, $(df -h --output=avail /root | tail -n 1 | tr -d ' ') free in /root"
}

# Repack each vendor package that the plugin pins (==) and /opt/conda has at exactly that version
# into a wheel, as Foretoken's sdk_audio.py does for torchaudio: the same MetaX binaries, installed
# into the venv by the resolver, without the vendor index (blocked from some instances).
# Usage: repack_sdk OUT_DIR REQUIREMENT_FILE...
repack_sdk() {
    "$SDK_PY" -I - "$@" "${PINS[@]}" << 'EOF'
import importlib.metadata as m, re, sys, zipfile
from email.parser import Parser
from pathlib import Path
from wheel.wheelfile import WheelFile
norm = lambda n: re.sub(r"[-_.]+", "-", n).lower()
out, args = Path(sys.argv[1]), sys.argv[2:]
lines = [a for a in args if "==" in a]
for f in (a for a in args if "==" not in a):
    lines += Path(f).read_text().splitlines()
pins = {norm(n): v for n, v in (re.match(r"\s*([A-Za-z0-9_.-]+)\s*==\s*(\S+)", l).groups()
        for l in lines if re.match(r"\s*[A-Za-z0-9_.-]+\s*==", l))}
pins.pop("torchaudio", None)  # sdk_audio.py packs it
for d in m.distributions():
    if pins.get(norm(d.metadata["Name"])) != d.version:
        continue
    wheel_meta, files = d.read_text("WHEEL"), d.files
    if not wheel_meta or files is None:
        print("cannot repack (no WHEEL or RECORD):", d.metadata["Name"], d.version)
        continue
    tag = Parser().parsestr(wheel_meta).get_all("Tag")[0]
    stem = Path(d._path).name.removesuffix(".dist-info")  # keep the dist-info spelling
    with WheelFile(out / f"{stem}-{tag}.whl", "w", compression=zipfile.ZIP_STORED) as w:
        for f in files:
            if f.is_absolute() or ".." in f.parts or "__pycache__" in f.parts or (
                f.parent.name.endswith(".dist-info") and f.name in {"RECORD", "INSTALLER", "REQUESTED", "direct_url.json"}):
                continue  # scripts outside the package are regenerated from entry_points.txt
            if d.locate_file(f).is_file():
                w.write(d.locate_file(f), str(f))
    print("repacked", stem)
EOF
}

# Package list of /opt/conda, to prove the install leaves it unchanged.
conda_inventory() { "$SDK_PY" -m pip list --format=freeze 2> /dev/null; }

# Download (or reuse) an archive into CACHE/sources and check that it reads whole and is GitHub's
# archive of REV (one top folder <repo>-REV/). Usage: fetch NAME REPO REV
# Where GitHub's archive host is blocked, bootstrap.sh copies the archives there from the PC.
fetch() {
    local name=$1 file=$CACHE/sources/$1-$3.tar.gz top
    if [ ! -e "$file" ]; then
        curl --fail --location --retry 3 --output "$file.part" "${GITHUB_MIRROR%/}/$2/archive/$3.tar.gz" ||
            die "Cannot download $file (codeload.github.com refused on 13 November); copy it from the PC: bootstrap.sh"
        mv "$file.part" "$file"
    fi
    if ! top=$(tar -tzf "$file" | sed -n 1p) || [[ $top != *-"$3"/ ]]; then
        mv "$file" "$file.bad-$STAMP"
        die "$name archive is damaged or not revision $3; kept as $file.bad-$STAMP"
    fi
    echo "$file"
}

# Apply one stage of Foretoken's ordered patches; a hunk needing fuzz or already applied fails.
apply_patches() {
    local p
    while IFS= read -r p; do
        patch --batch --forward --fuzz=0 --strip=1 --directory "$2" < "$FT/$p" || die "Patch $p failed on $2"
    done < <("$SDK_PY" -I -c 'import json, sys; print("\n".join(json.load(open(sys.argv[1]))["patches"][sys.argv[2]]))' \
        "$FT/source-environment.json" "$1")
}

# Imports, versions, platform, model registry, native extension, installed patch and CLI.
validate() {
    local py=$PREFIX/.venv/bin/python
    [ -x "$py" ] || return 1
    # shellcheck source=/dev/null
    (. "$PREFIX/activate" && "$py" -I - "$GLM_ARCH" "${PINS[@]}" << 'EOF'
import importlib.metadata as m, inspect, sys
import torch, torchaudio, mcoplib, deep_gemm.fp8_attention as fa
import vllm, vllm_metax, vllm_metax.cumem_allocator
from vllm.platforms import current_platform
from vllm.model_executor.models.registry import ModelRegistry
arch, pins = sys.argv[1], sys.argv[2:]
for pin in pins:
    name, want = pin.split("==")
    assert m.version(name) == want, f"{name} {m.version(name)} != {want}"
assert "metax" in type(current_platform).__module__, f"platform {type(current_platform)}"
assert arch in ModelRegistry.get_supported_archs(), f"{arch} not registered"
assert "get_paged_mqa_logits_metadata" in inspect.getsource(fa), "DeepGEMM schedule patch missing"
print("validated:", {d: m.version(d) for d in ("vllm", "vllm-metax", "torch", "torchaudio", "mcoplib",
      "deep-gemm", "triton", "transformers", "compressed-tensors")},
      "platform", type(current_platform).__name__, "gpus", torch.cuda.device_count())
EOF
    ) && "$PREFIX/.venv/bin/vllm" --version
}

# Parse the checkpoint's config and quantization settings with the new runtime (config files only).
check_model_config() {
    if [ ! -r "$MODEL_DIR/config.json" ]; then
        log "WARNING: $MODEL_DIR/config.json unreadable; checkpoint config not parsed"
        return 0
    fi
    # shellcheck source=/dev/null
    (. "$PREFIX/activate" && "$PREFIX/.venv/bin/python" -I - "$MODEL_DIR" << 'EOF'
import sys
from vllm.config import ModelConfig
c = ModelConfig(model=sys.argv[1], quantization="compressed-tensors", dtype="bfloat16")
print("checkpoint config:", c.architectures, c.quantization, c.max_model_len)
EOF
    )
}

reuse_or_set_aside() {
    if [ -r "$PREFIX/VALIDATED.json" ]; then
        grep -qF "\"fingerprint\": \"$FINGERPRINT\"" "$PREFIX/VALIDATED.json" ||
            die "$PREFIX was built for a different environment (see its VALIDATED.json); set PREFIX to a new path"
        validate || die "$PREFIX is validated but fails its checks now; left unchanged for inspection"
        log "Reusing validated runtime $PREFIX; nothing rebuilt. Activate: source $PREFIX/activate"
        exit 0
    fi
    if [ -e "$PREFIX" ]; then
        mv "$PREFIX" "$PREFIX.failed-$STAMP"
        log "Unvalidated $PREFIX kept as $PREFIX.failed-$STAMP; building a fresh one"
    fi
}

main() {
    local began=$SECONDS conda_before src wheels lock py site
    STAMP=$(date +%Y%m%d-%H%M%S)
    mkdir -p "$CACHE"/{sources,tools,wheels,vendor-wheels,logs,uv}
    LOG=$CACHE/logs/install-$STAMP.log
    exec > >(tee -a "$LOG") 2>&1
    exec 9> "$CACHE/install.lock"
    flock -n 9 || die "Another install-glm-runtime.sh is running"
    trap 'log "FAILED during: ${STEP:-start}. Log: $LOG. $PREFIX (if created) is not validated; rerunning renames it aside and reuses cached sources and wheels"' ERR
    step "Checking the instance"
    preflight
    reuse_or_set_aside
    conda_before=$(conda_inventory)

    step "Installing uv $UV_VERSION into $CACHE/tools (not into /opt/conda)"
    UV=$CACHE/tools/uv-$UV_VERSION/bin/uv
    [ -x "$UV" ] || "$SDK_PY" -m pip install --disable-pip-version-check --no-deps \
        --target "$CACHE/tools/uv-$UV_VERSION" "uv==$UV_VERSION"
    export UV_CACHE_DIR=$CACHE/uv UV_INDEX_STRATEGY=unsafe-best-match
    if [ -z "${UV_DEFAULT_INDEX:-}" ]; then
        UV_DEFAULT_INDEX=$("$SDK_PY" -m pip config get global.index-url 2> /dev/null || true)
        UV_DEFAULT_INDEX=${UV_DEFAULT_INDEX/#http:/https:} # the stock image's Aliyun mirror serves HTTPS too
    fi
    if [ -n "$UV_DEFAULT_INDEX" ]; then export UV_DEFAULT_INDEX; fi
    # Vendor wheels: /opt/conda's builds (repacked below), CACHE/vendor-wheels (copied from the PC when
    # the MetaX index is blocked, as on the 13 November instance), and the MetaX index when reachable.
    if curl -fsS --max-time 15 -o /dev/null "$METAX_INDEX/mcoplib/"; then
        export UV_EXTRA_INDEX_URL=$METAX_INDEX
    else
        log "MetaX index unreachable; vendor wheels come from /opt/conda and $CACHE/vendor-wheels only"
    fi
    FIND=(--find-links "$PREFIX/sdk-wheels" --find-links "$CACHE/vendor-wheels")

    step "Fetching pinned sources into $CACHE/sources"
    src=$(fetch foretoken "$FORETOKEN_REPO" "$FORETOKEN_REV")
    FT=$CACHE/foretoken-$FORETOKEN_REV/deploy/inference-engines/vllm-metax
    if [ ! -d "$FT" ]; then
        mkdir "$CACHE/foretoken-$FORETOKEN_REV"
        tar -xzf "$src" --strip-components=1 -C "$CACHE/foretoken-$FORETOKEN_REV"
    fi
    mkdir -p "$(dirname "$PREFIX")"
    mkdir "$PREFIX" "$PREFIX/third_party" "$PREFIX/logs"
    for t in metax core; do
        read -r repo rev ver < <("$SDK_PY" -I -c 'import json, sys; s = json.load(open(sys.argv[1]))[sys.argv[2]]
print(s["repository"], s["revision"], s["version"])' "$FT/source-environment.json" "$t")
        name=$([ "$t" = metax ] && echo vllm-metax || echo vllm)
        src=$(fetch "$name" "$repo" "$rev")
        mkdir "$PREFIX/third_party/$name"
        tar -xzf "$src" --strip-components=1 -C "$PREFIX/third_party/$name"
        if [ "$t" = metax ]; then PLUGIN_VERSION=$ver PLUGIN_REV=$rev; else CORE_VERSION=$ver CORE_REV=$rev; fi
    done

    step "Applying Foretoken's source patches with fuzz 0"
    apply_patches metax "$PREFIX/third_party/vllm-metax"
    apply_patches core "$PREFIX/third_party/vllm"

    step "Creating the venv from $SDK_PY (no system site-packages)"
    "$UV" venv "$PREFIX/.venv" --python "$SDK_PY"
    py=$PREFIX/.venv/bin/python
    {
        printf 'export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}\n'
        printf 'source %q %q\n' "$PREFIX/third_party/vllm-metax/env.sh" "$MACA_PATH"
        printf 'export CPATH=%q${CPATH:+:$CPATH}\n' "$MACA_PATH/include:$MACA_PATH/include/mcr"
        printf 'export CUBRIDGE_HOME=%q\n' "$PREFIX"
        printf 'export CUDA_PATH=%q\n' "$PREFIX/cu-bridge/CUDA_DIR"
        printf 'source %q\n' "$PREFIX/.venv/bin/activate"
    } > "$PREFIX/activate"
    printf '%s\n' "${PINS[@]}" > "$PREFIX/constraints.txt"
    # A lock from an earlier validated install pins every other package too (local wheels excluded).
    for lock in "$CACHE/requirements.lock" "$here/glm-runtime.lock"; do
        if [ -r "$lock" ]; then
            grep -vE '^(torch|torchaudio|vllm|vllm-metax|mcoplib)==|@ ' "$lock" >> "$PREFIX/constraints.txt"
            log "Constraining to $lock"
            break
        fi
    done
    export UV_CONSTRAINT=$PREFIX/constraints.txt
    # shellcheck source=/dev/null
    . "$PREFIX/activate"
    export MAX_JOBS=$JOBS CMAKE_BUILD_PARALLEL_LEVEL=$JOBS USE_PRECOMPILED_KERNEL=1

    step "Packing the SDK's torchaudio and pinned vendor packages from /opt/conda into wheels"
    "$SDK_PY" "$FT/sdk_audio.py" "$PREFIX" "$SDK_PY"
    repack_sdk "$PREFIX/sdk-wheels" "$PREFIX"/third_party/vllm-metax/requirements/{maca_private,build}.txt

    step "Installing build requirements"
    "$UV" pip install --python "$py" "${FIND[@]}" -r "$PREFIX/third_party/vllm-metax/requirements/build.txt"

    wheels=$CACHE/wheels/$FP_ID
    if compgen -G "$wheels/vllm_metax-*.whl" > /dev/null && compgen -G "$wheels/vllm-*.whl" > /dev/null; then
        step "Reusing the vLLM and vLLM-MetaX wheels built for this environment from $wheels"
        mkdir "$PREFIX/wheels"
        cp "$wheels"/*.whl "$PREFIX/wheels/"
    else
        step "Building wheels with $JOBS jobs: vLLM-MetaX (USE_PRECOMPILED_KERNEL=1), vLLM (empty target)"
        SETUPTOOLS_SCM_PRETEND_VERSION=$PLUGIN_VERSION VLLM_TARGET_DEVICE=cuda             "$UV" build --python "$py" --wheel --no-build-isolation --out-dir "$PREFIX/wheels"             "$PREFIX/third_party/vllm-metax"
        VLLM_VERSION_OVERRIDE=$CORE_VERSION VLLM_TARGET_DEVICE=empty             "$UV" build --python "$py" --wheel --no-build-isolation --out-dir "$PREFIX/wheels"             "$PREFIX/third_party/vllm"
    fi

    step "Installing the wheels and their dependencies"
    "$UV" pip install --python "$py" "${FIND[@]}" "$PREFIX"/sdk-wheels/*.whl "$PREFIX"/wheels/*.whl
    site=$("$py" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
    step "Applying Foretoken's installed-package patch (DeepGEMM)"
    apply_patches installed "$site"
    "$UV" pip check --python "$py"

    step "Validating"
    validate
    check_model_config
    conda_after=$(conda_inventory)
    [ "$conda_after" = "$conda_before" ] || die "/opt/conda package list changed during the install"

    step "Recording the lock and manifest"
    "$UV" pip freeze --python "$py" > "$PREFIX/requirements.lock"
    cp "$PREFIX/requirements.lock" "$CACHE/requirements.lock"
    # Hashes and source index of every index-resolved package; local wheels are listed in the manifest.
    grep -v '@ ' "$PREFIX/requirements.lock" | grep -vE '^(torchaudio|vllm|vllm-metax)==' |
        "$UV" pip compile --quiet - --python "$py" "${FIND[@]}" --generate-hashes --emit-index-annotation --no-header \
            -o "$PREFIX/requirements-hashes.lock" ||
        log "WARNING: hash lock not produced; requirements.lock still pins every version"
    if [ ! -d "$wheels" ]; then
        mkdir "$wheels"
        cp "$PREFIX"/wheels/*.whl "$wheels/"
    fi
    "$SDK_PY" -I - "$PREFIX" "$FINGERPRINT" "$LOG" $((SECONDS - began)) "$GPUS" \
        "foretoken=$FORETOKEN_REV" "vllm-metax=$PLUGIN_REV" "vllm=$CORE_REV" << 'EOF'
import json, sys
from pathlib import Path
from datetime import datetime, timezone
prefix, fingerprint, log, seconds, gpus = sys.argv[1:6]
p = Path(prefix)
wheels = {f"{d}/{w.name}": {"bytes": w.stat().st_size}
          for d in ("wheels", "sdk-wheels") for w in sorted((p / d).glob("*.whl"))}
manifest = {"fingerprint": fingerprint, "validated": datetime.now(timezone.utc).isoformat(),
            "install_seconds": int(seconds), "gpus_seen": int(gpus), "log": log,
            "source_revisions": dict(a.split("=", 1) for a in sys.argv[6:]),
            "constraints": (p / "constraints.txt").read_text().split(), "wheels": wheels,
            "lock": "requirements.lock", "hash_lock": "requirements-hashes.lock"}
(p / "VALIDATED.json").write_text(json.dumps(manifest, indent=1) + "\n")
EOF
    cp "$LOG" "$PREFIX/logs/"
    log "VALIDATED in $((SECONDS - began)) s: $PREFIX. Activate: source $PREFIX/activate"
    log "Keep for the next instance: $PREFIX/{VALIDATED.json,requirements.lock,requirements-hashes.lock} and $wheels"
}

[[ ${BASH_SOURCE[0]} == "$0" ]] || return 0 # sourced by test_install_glm_runtime.sh: functions only
main "$@"
