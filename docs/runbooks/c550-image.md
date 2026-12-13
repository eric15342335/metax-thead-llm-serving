# Refreshing a MetaX MACA image

This build takes any MetaX MACA image and returns an upload tarball with Ubuntu
updates, current Python packages, a MetaX-enabled `nvtop`, and optionally an SGLang
branch installed over the vendor's build. Rerun it for the next vendor image instead
of copying and editing it.

```powershell
./serve/c550/runtimes/maca-image/refresh.ps1 `
    -BaseImage sglang_0.5.19-maca.ai3.10.1.13-torch2.10-py312-ubuntu22.04-amd64:sglang `
    -Tag sglang_0.5.21-maca.ai3.10.1.13-torch2.10-py312-ubuntu22.04-amd64:sglang `
    -SglangBranch release/v0.5.21 `
    -OutputTar serve/c550/runtimes/images/sglang-0.5.21.tar
```

For a non-SGLang image, pass `-SglangBranch ''`; the updates, pip upgrades and `nvtop`
still apply. Add `-BaseTar <path>` if the base image is not loaded yet so the script
loads it first.

## When the panel refuses the upload

`解析镜像文件失败: 系统错误` (failed to parse image file: system error) sounds like a
bad archive, but it usually means the upload broke. The panel receives the file in
chunks and assembles them, so a dropped upload leaves a truncated tar that fails to
parse. When the same upload failed again, the error was explicit: `incomplete upload
chunks: got 0 chunks with max index -1`. Treat both errors as upload failures, not bad
files.

Test the archive's shape before changing the build process. Building on `alpine`,
saving it, and uploading the 3.5 MB result takes minutes instead of a 15 GB upload.
Three such test images imported through this panel untouched: OCI media types, Docker
schema 2 media types, and a bare `name:tag` with no registry path. Vendor tarballs that
import also use a nested index and `zstd` layers. Keep `--provenance=false` on the build
and `--platform linux/amd64` on the save so the archive matches the single
`linux/amd64` manifest in vendor tarballs, though neither flag fixes an import error.

A smaller file helps because there are fewer chunks to lose. Flattening the image
collapses its layers into one and drops overwritten data from earlier layers. On this
image, it recovered 2.3 GB of 46.9 GB, which is not enough to matter.

## Building inside an instance instead of uploading

`refresh-in-instance.sh` runs the Dockerfile's steps inside a running platform instance.
You then save the result through the panel's save-as-image button without uploading an
archive. Copy `refresh-in-instance.sh` and `safe_upgrade.py` to `/root/maca-refresh/`
and run the script there. It writes the same evidence files as the Dockerfile, and the
panel captures `/root` with the rest of the container filesystem. Because the SGLang
install is editable, `$WORKSPACE/sglang-src` must remain in place for the image to
import it.

An instance reaches `mirrors.aliyun.com` and `codeload.github.com` directly, with no
proxy configured or needed. `pip` already uses the Aliyun PyPI mirror over plain HTTP
with a matching `trusted-host`. Because `github.com` times out, `git clone` hangs where
a `codeload.github.com` tarball succeeds, so the script downloads both SGLang and nvtop
as tarballs. Unpacking the SGLang tree at `$WORKSPACE/sglang-src` beforehand skips the
SGLang download. The vendor image includes `wget` but not `curl`, `git` or `cmake`, so a
connectivity check written with `curl` fails even if the network is fine.

## The rule that protects the vendor's work

MetaX compiles its own `torch`, `flashinfer`, `flash_attn` and MACA kernel wheels.
Installing any of them from PyPI silently swaps a MACA build for a CUDA build, which
cannot run on a C550 or a PPU. `torchao`, `torchcodec`, `torch_memory_saver` and
`humming-kernels` carry no vendor marker in their version and look like ordinary PyPI
packages, so the only dependable signal is what their compiled extensions link against.

`safe_upgrade.py` inspects the `.so` files of every installed distribution and pins a
package if any of these conditions apply:

| Reason | What it catches |
| --- | --- |
| vendor version string (`maca`, `metax`, `mcoplib`) | `torch`, `triton`, `flash_attn_3`, `mcoplib`, and 30-odd more |
| links the MACA runtime, libtorch or CUDA | the wheels above that PyPI would replace with CUDA builds |
| vendor or CUDA namespace (`mx*`, `maca*`, `nvidia-*`, `cuda-*`) | the SDK's own Python packages and the bundled CUDA libraries |
| ABI frozen (`numpy`) | upgrading numpy from 1.x to 2.x breaks every extension compiled against 1.x |
| conda toolchain | upgrading conda's own stack with pip breaks the environment manager |

Everything else is upgraded as far as the dependency graph allows. The declared
requirements of the installed distributions become pip constraints, giving the newest
self-consistent environment. Taking the latest version of each package would bypass the
exact pins the vendor tested and turn the build into a different image.

Run `safe_upgrade.py classify` against any image to see the split without changing
anything:

```powershell
Get-Content -Raw serve/c550/runtimes/maca-image/safe_upgrade.py |
    docker run -i --rm --entrypoint /opt/conda/bin/python <image> - classify
```

## nvtop

The build compiles nvtop from the commit this workspace has run on C550 hosts with
`-DMETAX_SUPPORT=ON`, following [docs/runbooks/nvtop-metax.md](nvtop-metax.md).
The compiler and cmake live in a discarded build stage, so the final image adds
`/usr/local/bin/nvtop` and three runtime libraries without a toolchain. If the base
image already has a packaged `/usr/bin/nvtop`, it stays in place.

## What the build records inside the image

Written under `/sgl-workspace/` for inspection on the GPU host after upload:

- `maca-held.txt`: MACA SDK packages held before `apt-get upgrade`.
- `apt-before.txt`, `apt-after.txt`, `apt-changed.txt`: dpkg versions before, after and changed.
- `pip-before.txt`, `pip-after.txt`, `pip-changed.txt`: pip versions before, after and changed.
- `pip-pinned.txt`: pin verdict and reason for each package.
- `pip-constraints.txt`: constraints used for the upgrade.

## What this does not establish

The PC has no MetaX GPU, so the build verifies imports, confirms that no pinned package
moved, and checks that a pin explains every remaining dependency conflict. It does not
run a kernel. A deep import segfaults in the MACA runtime here (`mctlassEx`: "get device
failed") because no device is present, not because of a defect. Serving and anything
touching a kernel are first proven by the smoke gate on the GPU host.

Some declared pins on a new SGLang branch cannot be satisfied without undoing the
vendor's work. `sglang-kernel` is the clearest case: the branch asks for a version that
MetaX has not published as a MACA build. Those packages stay at the versions already in
the image and are listed in `pip-pinned.txt`. A missing kernel symbol shows up on the
GPU host, not here.
