# CPU and RAM checks — 29 October 2026

Instance `ds-v4-flash-preview-infer-metax--c0c9b1290427-s7zewjtgur`, SSH port 31189. The container sees 224 logical CPUs, two Intel Xeon Platinum 8480+ sockets and one NUMA node (node0, CPUs 0–223). Its CPU quota is 154 cores and its memory limit is 1,502,164,811,776 bytes. `/dev/shm` is a 1.4 TiB tmpfs; this confirms a shared-memory mount inside the container, not the physical host's NUMA layout.

- [memory.json](memory.json): existing `remote-results/memory.c`, SHA-256 `62125317171dd10593d40a21c902f21020200baa1d72beb1515c28615bc29431`; compiled with `gcc -O3 -march=native -fopenmp`, run with `OMP_PROC_BIND=spread` and a 180-second timeout. Three 1 GiB arrays; median of five timed runs after warmup. Copy and triad counts include reads and writes. Sampled triad checks passed.
- [cpu.json](cpu.json): existing `remote-results/benchmark.py`, SHA-256 `aa592f5d404348bfea5070b396b82667d3d554c95991ab36dbdaceec2b82fed5`; run with `--cpu --output /root/cpu-ram-benchmark-20261029/cpu.json` and a 180-second timeout. FP32 4096-square matrix multiplication uses 2×N³ operations, with median of five samples after two warmups; output correctness was checked. SHA-256 uses a 64 MiB input and median of seven samples.

These are short microbenchmarks, not sustained peak or thermal measurements. The code tests up to 64 threads; no full-core scaling test was run.
