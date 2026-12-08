# Build nvtop with MetaX support

The following recipe was supplied by the user for building upstream nvtop with MetaX support on an Ubuntu server. It was verified on the DeepSeek preview instance on 29 October, subject to the package note below. A shallow clone of the default branch is a moving snapshot, not a pinned release.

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

This recipe is also built into container images by
[projects/metax-runtime/maca-image/](../projects/metax-runtime/maca-image/README.md), at the pinned
commit below and in a build stage that is discarded, so the image gains the binary without a
toolchain. The instructions below remain the route for a running server.

Run from the directory where the new `nvtop` source directory should be created, such as `/root`. The last command runs the build; it does not install it system-wide. `--no-upgrade` skips explicitly requested installed packages but does not prevent dependency upgrades. `lib/server-packages.sh` installs such upgrades and records the versions before and after.

The [27 October observation](../projects/deepseek/docs/throughput-optimization-2026-10-27.md) records a working 3.3.2 snapshot at `/root/nvtop/build/src/nvtop`, with `/usr/local/bin/nvtop` linked to it. It does not establish that the recipe above was the command used for that build.

On 29 October 2026, the documented source and build commands succeeded on the DeepSeek preview instance at SSH 31189, using upstream commit `71094a9f7dfbfe7cbe9faebfdf055e580a034283`. The MetaX backend was compiled, and a short terminal capture showed devices 0–7 as MXC550. `/usr/local/bin/nvtop` links to `/root/nvtop/build/src/nvtop` (3.3.2), leaving packaged `/usr/bin/nvtop` intact. The user authorized nine dependency upgrades to install the build prerequisites. The server remained healthy and its arithmetic smoke test passed afterwards.

On 30 October, the same pinned commit was built on the 0731 deployment instance at SSH 32627 with `METAX_SUPPORT=ON` and `-j$(nproc)`. The build reports nvtop 3.3.2; `/usr/local/bin/nvtop` links to `/root/nvtop/build/src/nvtop`, and `nvtop` lists all eight C550 GPUs. `htop` 3.0.5 and `btop` 1.2.3 are installed. Ubuntu APT sources now use Huawei Cloud; the original `sources.list` is preserved in `/root/apt-backup-huawei-32627/`. At the user's request, `apt-get full-upgrade --no-remove` upgraded 67 packages and removed none. The vLLM service restarted successfully and the 0731 arithmetic smoke test passed after the upgrade.

On 14 November, the instance at SSH 32344 had lost `/root/nvtop` and the build packages. `lib/server-packages.sh` installed them with no upgrades or removals, and the same pinned commit was fetched and built with `METAX_SUPPORT=ON` and `-j$(nproc)` (224 CPUs). `/usr/local/bin/nvtop` links to `/root/nvtop/build/src/nvtop` (3.3.2), and `nvtop -s` lists eight MXC550 devices.

On 15 November, SSH 30831 (four C550s), the same pinned commit was built with `METAX_SUPPORT=ON` and `-j77`, matching the container CPU quota. `/usr/local/bin/nvtop` links to `/root/nvtop/build/src/nvtop`; version 3.3.2 and `nvtop -s` confirmed all four MXC550 devices. The user explicitly authorized a full Ubuntu upgrade and C550 nvtop installation: 87 packages upgraded with no removals, followed by prerequisites through `lib/server-packages.sh`. MACA 3.8.2.6 and KMD 3.8.30 remained in place, and a torch BF16 GPU matmul passed afterwards. Plans, package inventories and build/device logs are retained with the W4A8 run evidence under `projects/deepseek/results/20261115-0731-w4a8/`.

