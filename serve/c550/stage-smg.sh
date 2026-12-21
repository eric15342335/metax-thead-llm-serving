#!/usr/bin/env bash
# Stage smg 1.15.0 Python+Rust bundle with bundled glibc runtime libs under $BASE/bin.
# Usage: ./stage-smg.sh [BASE_DIR]
# Expects .smg-site.tar and .smg-runtime-libs.tar in $BASE_DIR (or SMG_SITE_TAR / SMG_RUNTIME_TAR).
set -euo pipefail

BASE=${1:-${PD_ROUTER_BASE:-/root/deepseek-w8a8}}
BUNDLE=${SMG_BUNDLE:-$BASE/bin/smg-1.15.0.bundle}
SITE_TAR=${SMG_SITE_TAR:-$BASE/.smg-site.tar}
RUNTIME_TAR=${SMG_RUNTIME_TAR:-$BASE/.smg-runtime-libs.tar}
PYTHON=${SMG_PYTHON:-/opt/conda/bin/python}
WRAPPER=$BASE/bin/smg

log() { printf '%s %s\n' "$(date '+%F %T')" "$*"; }
die() { log "ERROR: $*" >&2; exit 1; }

[ -f "$SITE_TAR" ] || die "Missing site tarball: $SITE_TAR"
[ -f "$RUNTIME_TAR" ] || die "Missing runtime libs tarball: $RUNTIME_TAR"
[ -x "$PYTHON" ] || die "Python not executable: $PYTHON"

mkdir -p "$BUNDLE/site" "$BUNDLE/runtime" "$BASE/bin"
tar -xf "$SITE_TAR" -C "$BUNDLE/site"
tar -xf "$RUNTIME_TAR" -C "$BUNDLE/runtime"

cat > "$WRAPPER" <<EOF
#!/usr/bin/env bash
set -euo pipefail
BASE_DIR=\$(cd "\$(dirname "\${BASH_SOURCE[0]}")" && pwd)
BUNDLE=\${SMG_BUNDLE:-\$BASE_DIR/smg-1.15.0.bundle}
PYTHON=\${SMG_PYTHON:-$PYTHON}
LD="\$BUNDLE/runtime/lib64/ld-linux-x86-64.so.2"
LP="\$BUNDLE/runtime/lib/x86_64-linux-gnu:\$BUNDLE/site/smg.libs:/opt/conda/lib:/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu"
export PYTHONPATH="\$BUNDLE/site\${PYTHONPATH:+:\$PYTHONPATH}"
if [ -x "\$LD" ]; then
    exec "\$LD" --library-path "\$LP" "\$PYTHON" -m smg "\$@"
fi
exec "\$PYTHON" -m smg "\$@"
EOF
chmod +x "$WRAPPER"

log "Staged smg wrapper: $WRAPPER"
"$WRAPPER" --version
