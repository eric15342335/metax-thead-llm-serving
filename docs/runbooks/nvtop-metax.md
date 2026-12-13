# Build nvtop with MetaX support

Get server-owner approval before running this recipe on a live Ubuntu server. `--no-upgrade`
only skips explicitly named packages that are already installed; `apt` can still upgrade
dependencies, and two verified builds included a full Ubuntu upgrade. `lib/server-packages.sh`
installs the same prerequisites, applies needed dependency upgrades without asking, and logs
package versions before and after.

Container images already bundle the binary through [c550-image.md](c550-image.md) without a
toolchain. No build was verified on T-Head PPU-ZW810; use `ppu-smi` there.

## Build recipe

Run these commands from the parent directory where the new `nvtop` directory should live, such
as `/root`. They build in place and run the binary from the build tree without a system-wide
install.

The clone command pulls a moving snapshot of the default branch. Every verified build below
checked out pinned commit `71094a9f7dfbfe7cbe9faebfdf055e580a034283`, producing nvtop 3.3.2.

In a container with a CPU limit, set `-j` to the cgroup quota. `nproc` reports the whole host.

```bash
sudo apt update
sudo apt install -y --no-upgrade git cmake build-essential \
  libncurses-dev libncursesw5-dev \
  libdrm-dev libsystemd-dev

git clone --depth 1 https://github.com/Syllo/nvtop.git

cmake -S nvtop -B nvtop/build \
  -DMETAX_SUPPORT=ON

cmake --build nvtop/build -j"$(nproc)"

./nvtop/build/src/nvtop
```

Rebuilt or restarted instances can lose the `nvtop` directory and the installed build packages.

## Verification

These builds ran in 2026 at the pinned commit. Verification only checked the device list;
utilization, memory, and power readings were not validated against `mx-smi`.

| Date | Hardware | Build parallelism | Result |
| --- | --- | --- | --- |
| 29 Oct | 8× C550 | `-j"$(nproc)"` | Terminal capture listed devices 0 to 7 as `MXC550`; 9 dependency upgrades authorized; arithmetic smoke test passed. |
| 30 Oct | 8× C550 | `-j$(nproc)` | Listed all cards; `apt-get full-upgrade --no-remove` upgraded 67 packages; vLLM restarted and arithmetic smoke test passed. |
| 14 Nov | 8× C550 | `-j$(nproc)` on 224 CPUs | Rebuilt via the package script after instance reset, zero upgrades; `nvtop -s` listed all cards. |
| 15 Nov | 4× C550 | `-j77`, cgroup quota | All cards confirmed; 87 packages upgraded and none removed, MACA 3.8.2.6 and kernel driver 3.8.30 intact; torch BF16 GPU matmul passed. |
