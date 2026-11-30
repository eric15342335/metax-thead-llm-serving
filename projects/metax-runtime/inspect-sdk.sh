#!/bin/bash
set -eu
cat /etc/os-release
printf '\nSDK directories\n'
ls -ld /opt/* /usr/local/* 2>/dev/null || true
printf '\nSDK version files\n'
for f in /opt/maca/version.txt /opt/maca/.version /opt/maca/version /opt/maca/Version.txt; do
    if [ -f "$f" ]; then printf '%s\n' "$f"; cat "$f"; fi
done
printf '\nTools\n'
for tool in python python3 pip pip3 cucc cmake gcc ninja; do command -v "$tool" || true; done
printf '\nPackaged wheels and inference libraries\n'
find /opt /usr/local -maxdepth 6 -type f \( -name '*.whl' -o -name '*mcop*' -o -name '*torch*dist-info*' -o -name '*version*.json' \) -print 2>/dev/null | head -n 100
printf '\nPython package metadata\n'
if command -v python3 >/dev/null; then
    python3 -c 'import sys, importlib.metadata as m; print(sys.version); wanted=("torch","mcop","vllm","sglang","tilelang","triton","tvm"); print("\n".join(sorted(d.metadata.get("Name", "")+"=="+d.version for d in m.distributions() if any(x in d.metadata.get("Name", "").lower() for x in wanted))))'
fi
