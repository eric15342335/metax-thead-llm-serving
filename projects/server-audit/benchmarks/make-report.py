"""Render existing benchmark JSON into a human-readable Markdown report."""
import json
from pathlib import Path

base = Path(__file__).resolve().parent
raw = base / "remote-results"
cpu = json.loads((base / "cpu.json").read_text())["cpu"]
memory = json.loads((base / "memory.json").read_text())
gpus = [json.loads((raw / f"gpu-{i}.json").read_text()) for i in range(8)]
collective = [json.loads(p.read_text()) for p in sorted(raw.glob("collective-rank-*.json"))]
assert len(gpus) == 8 and all("gpu" in g for g in gpus)

lines = [
    "# CPU, RAM, and GPU benchmark report — 24 October 2026",
    "",
    "## Scope and AIDA64 availability",
    "",
    "AIDA64 Extreme requires Windows; this server runs Ubuntu inside a container. Its GPGPU suite uses OpenCL. AIDA64 itself was therefore not run, and the measurements below are independent Linux microbenchmarks, **not AIDA64 scores**. No software was installed for these tests. [Official AIDA64 requirements](https://www.aida64.com/products/aida64-extreme), [GPGPU methodology](https://www.aida64.com/user-manual/benchmarks/gpgpu-benchmark?language_content_entity=en).",
    "",
    "## Method",
    "",
    "- GPU: MetaX PyTorch 2.10.0+metax3.8.2.2; all eight MetaX C550 devices tested individually, sequentially. Results use two warmups and seven timed repetitions, reporting the median. CPU matrix products use five timed repetitions.",
    "- GPU wall-clock timing synchronizes the device before and after each sample, including host launch/synchronization overhead. [PyTorch synchronization documentation](https://docs.pytorch.org/docs/stable/generated/torch.cuda.synchronize).",
    "- Square matrix multiplication uses N=4096 and 2×N³ floating-point operations. Inputs are all ones; every output is checked to be finite and equal to4096. This is an execution/correctness smoke check, not a numerical-error characterization with random matrices.",
    "- FP32 tests request `torch.backends.cuda.matmul.allow_tf32=False`; this flag alone does not establish how the proprietary MetaX implementation selects internal arithmetic. Do not interpret the FP32 row as a vendor-certified hardware precision result.",
    "- Device copy/fill use256MiB buffers. Copy GB/s counts one read plus one write (2×buffer bytes); fill counts one write. Pinned host-to-device/device-to-host rates count payload once. Rates use decimal GB/s.",
    "- CPU GEMM thread counts are explicitly set to1/8/32/64. RAM uses three1GiB arrays (3GiB working set), OpenMP, one warmup plus five measured iterations, with sampled triad correctness checks.",
    "- Default scheduler and NUMA placement were used; no affinity, NUMA rebinding, clock/power changes, or sustained thermal stress tests. These are bounded application-path samples, not guaranteed peak bandwidth or model tokens/second.",
    "",
    "## GPU results",
    "",
    "| GPU | FP32 TFLOP/s | FP16 TFLOP/s | BF16 TFLOP/s | Device copy GB/s | Device fill GB/s | H2D GB/s | D2H GB/s |",
    "|---|---:|---:|---:|---:|---:|---:|---:|",
]

def number(tests, test, field):
    value = tests.get(test, {}).get(field)
    return f"{value:.2f}" if value is not None else "unsupported/error"

for data in gpus:
    gpu = data["gpu"]
    t = gpu["tests"]
    cells = [str(gpu["index"])]
    cells += [number(t, dtype, "tflops") for dtype in ("torch.float32", "torch.float16", "torch.bfloat16")]
    cells += [number(t, test, "gbps") for test in ("device_copy", "device_fill", "pinned_h2d", "pinned_d2h")]
    lines.append("| " + " | ".join(cells) + " |")
    if gpu["errors"]:
        lines.append(f"\nGPU {gpu['index']} errors: `{json.dumps(gpu['errors'])}`\n")

lines += ["", "Independent GPU throughputs must not be added to claim simultaneous8-GPU or model throughput. All GPUs expose64GiB memory. Timing-process allocated GPU peaks were under2GiB perdevice.", "", "## CPU results", "", "| Threads | FP32 GEMM median ms | TFLOP/s |", "|---:|---:|---:|"]
for row in cpu["gemm"]:
    lines.append(f"| {row['threads']} | {row['median_s']*1000:.2f} | {row['tflops']:.3f} |")
lines += ["", f"Single-thread SHA-256 of a64MiB buffer: **{cpu['sha256']['gbps']:.3f}GB/s**, median{cpu['sha256']['median_s']*1000:.2f}ms over seven runs. This measures the installed OpenSSL/hashlib path, potentially using CPU cryptographic instructions.", "", "## RAM results", "", "| Threads | Copy GB/s (read+write) | Write GB/s | Triad GB/s (two reads+write) |", "|---:|---:|---:|---:|"]
for row in memory["stream"]:
    lines.append(f"| {row['threads']} | {row['copy_gbps']:.2f} | {row['write_gbps']:.2f} | {row['triad_gbps']:.2f} |")
lines += ["", "Copy counts2×array bytes; write1×; triad3×. Algorithmic byte counts exclude extra cache write-allocation traffic. First-touch placement began with the1-thread initialization; consequently these results are not a balanced dual-socket STREAM certification. No RAM latency or fault/stability test was performed.", "", "## Multi-GPU collective correctness", ""]
if len(collective) == 8 and all(r.get("passed") for r in collective):
    lines.append("**PASS:** all eight ranks completed a1MiB FP32 all-reduce through the installed `nccl`-named backend. Every output element was36 (sum of rank values1–8). This verifies this small collective path, not large-model distributed compatibility or interconnect peak speed.")
else:
    lines.append("The eight-rank collective did not produce eight successful rank results. Inspect `remote-results/collective.log` and rank JSON files; do not infer distributed-model support from individual GPU success.")
lines += ["", "## Reproducibility and files", "", "All remote files are under `/root/codex-audit-2026-10-24/benchmarks/`. Existing shared project paths were not used. Generated scripts contain no file-deletion operations. The reusable launch scripts pin temporary/cache paths under the same/root directory.", "", "During collection, updating the launcher file while its first bash process was still running caused bash to reread changed bytes and start a second pass. The extra pass was stopped by terminating only the exact benchmark processes, and process absence was verified. Initial CPU/RAM JSON files downloaded before that event are retained at this directory's top level and are the reported CPU/RAM sources. `remote-results/` preserves later remote artifacts separately. GPU rows use the completed perdevice JSON snapshots; timestamps and all sample durations are retained there. No result files were deleted.", "", "The initial gcc compile used its default temporary directory before the launcher cache environment was strengthened. Subsequent launches explicitly use/root for temporary/cache paths. No file cleanup command was issued.", "", "Reproduce with `bash /root/codex-audit-2026-10-24/benchmarks/run-benchmarks.sh`; run the small collective separately with `bash /root/codex-audit-2026-10-24/benchmarks/run-collective.sh`. Do not edit a launcher while its bash process is executing it.", "", "Skipped: native AIDA64, peak/vendor performance validation, long thermal stress, disk benchmarks, RAM latency, FP64/integer/AES GPU tests, and large-model inference/training. These microbenchmarks alone do not establish model compatibility.", ""]
report = "\n".join(lines)
for before, after in [
    ("equal to4096", "equal to 4096"), ("use256MiB", "use 256 MiB"),
    ("to1/8/32/64", "to 1/8/32/64"), ("three1GiB", "three 1 GiB"),
    ("(3GiB", "(3 GiB"), ("simultaneous8-GPU", "simultaneous 8-GPU"),
    ("expose64GiB", "expose 64 GiB"), ("under2GiB perdevice", "under 2 GiB per device"),
    ("of a64MiB", "of a 64 MiB"), ("GB/s**, median", " GB/s**, median "),
    ("ms over", " ms over"), ("counts2×", "counts 2×"), ("write1×", "write 1×"),
    ("triad3×", "triad 3×"), ("the1-thread", "the 1-thread"),
    ("a1MiB", "a 1 MiB"), ("was36", "was 36"), ("values1–8", "values 1–8"),
    ("same/root", "same `/root/`"), ("use/root", "use `/root/`"),
    ("perdevice JSON", "per-device JSON"),
]:
    report = report.replace(before, after)
(base / "benchmarks.md").write_text(report, encoding="utf-8")
print(base / "benchmarks.md")
