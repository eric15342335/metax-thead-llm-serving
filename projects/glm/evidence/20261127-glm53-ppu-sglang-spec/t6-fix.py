# Rewrite the broken --disable-prefill-cuda-graph line in launch-spec.sh as two proper lines.
p = "/root/glm-ppu-spec/launch-spec.sh"
bs = chr(92)
out = []
for line in open(p).read().splitlines():
    if "--disable-prefill-cuda-graph" in line:
        out += ["  --disable-prefill-cuda-graph " + bs, "  --enable-metrics"]
    else:
        out.append(line)
open(p, "w").write("\n".join(out) + "\n")
