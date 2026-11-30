#!/usr/bin/env bash
# Run only after the instance is resumed. Collects evidence; installs nothing.
set -u
cd /root || exit 1
evidence_dir=/root/metax-v41-upgrade/evidence
mkdir -p "$evidence_dir"
evidence_log="$evidence_dir/preflight-$(date -u +%Y%m%dT%H%M%SZ).log"
{
  printf '\nSYSTEM\n'
  date -u
  uname -a
  cat /etc/os-release
  printf '\nGPU AND RUNTIME VERSIONS\n'
  if command -v mx-smi >/dev/null 2>&1; then
    mx-smi --show-version
    mx-smi --show-memory
  else
    printf 'mx-smi is unavailable; verify the platform image before proceeding.\n'
  fi
  if test -r /opt/maca/Version.txt; then cat /opt/maca/Version.txt; fi
  printf '\nCONTAINER LIMITS AND MEMORY\n'
  for evidence_file in /sys/fs/cgroup/cpu.max /sys/fs/cgroup/memory.max /sys/fs/cgroup/memory.current /sys/fs/cgroup/memory.events; do
    if test -r "$evidence_file"; then printf '%s\n' "$evidence_file"; cat "$evidence_file"; fi
  done
  df -h /root
  printf '\nPYTHON METADATA (NO GPU IMPORT)\n'
  if command -v python3 >/dev/null 2>&1; then
    PYTHONDONTWRITEBYTECODE=1 python3 -B - <<'PY'
import importlib.metadata as metadata
import platform
import sys
print('executable:', sys.executable)
print('python:', platform.python_version())
for package in ['torch', 'transformers', 'sglang', 'vllm', 'vllm-metax', 'mcoplib', 'triton', 'tilelang', 'apache-tvm-ffi']:
    try:
        print(package, metadata.version(package))
    except metadata.PackageNotFoundError:
        print(package, 'not installed')
PY
  fi
} > "$evidence_log" 2>&1
cat "$evidence_log"
printf '\nEvidence saved to %s\n' "$evidence_log"
