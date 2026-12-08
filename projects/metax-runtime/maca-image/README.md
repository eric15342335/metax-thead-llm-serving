# Refreshing a MetaX MACA image

One build that takes any MetaX MACA image and returns an upload tarball with Ubuntu
updates, current Python packages, a MetaX-enabled `nvtop`, and optionally an SGLang
branch installed over the vendor's own build. It is meant to be rerun for the next
vendor image rather than copied and edited.

```powershell
./projects/metax-runtime/maca-image/refresh.ps1 `
    -BaseImage sglang_0.5.19-maca.ai3.10.1.13-torch2.10-py312-ubuntu22.04-amd64:sglang `
    -Tag sglang_0.5.21-maca.ai3.10.1.13-torch2.10-py312-ubuntu22.04-amd64:sglang `
    -SglangBranch release/v0.5.21 `
    -OutputTar projects/metax-runtime/sglang-0.5.21.tar
```

For an image that is not SGLang, pass `-SglangBranch ''`; the updates, the pip
upgrades and `nvtop` still apply. Add `-BaseTar <path>` when the base image is not
loaded yet and the script should load it first.

## When the panel refuses the upload

`解析镜像文件失败: 系统错误` (failed to parse image file: system error) reads like a
complaint about the archive, and it usually is not one. The panel takes the file in
chunks and assembles them, so a dropped upload leaves a truncated tar that then fails
to parse. The same upload failing again said so outright: `incomplete upload chunks:
got 0 chunks with max index -1`. Treat both messages as the upload, not the file.

Test the archive's shape before changing how it is built, because it costs minutes
rather than a 15 GB upload. Build an image on top of `alpine`, save it, and upload the
3.5 MB result. Three such images went through this panel untouched: OCI media types,
Docker schema 2 media types, and a bare `name:tag` with no registry path. So the parser
accepts all of those, and a nested index and `zstd` layers appear in vendor tarballs
that import. `--provenance=false` on the build and `--platform linux/amd64` on the save
are still worth keeping, since they hold the archive to the single `linux/amd64`
manifest the vendor tarballs carry, but neither one cures an import error.

What does help is a smaller file, because it is fewer chunks to lose. Flattening the
image collapses the layers into one and drops whatever earlier layers had already
overwritten. On this image it recovered 2.3 GB of 46.9 GB, which is not enough to
matter.

## Building inside an instance instead of uploading

`refresh-in-instance.sh` runs the Dockerfile's steps in a running platform instance,
so the result becomes a new image through the panel's save-as-image button and no
archive is uploaded at all. Copy it and `safe_upgrade.py` to `/root/maca-refresh/` and
run it there; it leaves the same evidence files the Dockerfile does, and the panel
captures `/root` along with the rest of the container filesystem. The SGLang install is
editable, so `$WORKSPACE/sglang-src` has to stay where it is for the image to import it.

The instance's network decides how the script fetches its sources. An instance reaches
`mirrors.aliyun.com` and `codeload.github.com` directly, with no proxy configured and
none needed, and `pip` already points at the Aliyun PyPI mirror over plain HTTP with a
matching `trusted-host`. `github.com` itself times out, so a `git clone` hangs where a
`codeload.github.com` tarball succeeds, and the script fetches both SGLang and nvtop
that way. Unpacking the SGLang tree at `$WORKSPACE/sglang-src` beforehand skips its
download. Note that `curl`, `git` and `cmake` are absent from the vendor image while
`wget` is present, so a connectivity check written with `curl` reports a failure that
says nothing about the network.

## The rule that protects the vendor's work

MetaX compiles its own `torch`, `flashinfer`, `flash_attn` and MACA kernel wheels.
Installing any of them from PyPI silently swaps a MACA build for a CUDA build, which
cannot run on a C550 or a PPU. Some of those wheels carry no vendor marker in their
version at all — `torchao`, `torchcodec`, `torch_memory_saver` and `humming-kernels`
look like ordinary PyPI packages — so the only dependable signal is what their
compiled extensions link against.

`safe_upgrade.py` reads every installed distribution's `.so` files and pins the
package when any of these holds:

| Reason | What it catches |
| --- | --- |
| vendor version string (`maca`, `metax`, `mcoplib`) | `torch`, `triton`, `flash_attn_3`, `mcoplib`, 30-odd more |
| links the MACA runtime, libtorch or CUDA | the wheels above that PyPI would replace with CUDA builds |
| vendor or CUDA namespace (`mx*`, `maca*`, `nvidia-*`, `cuda-*`) | the SDK's own Python packages and the bundled CUDA libraries |
| ABI frozen (`numpy`) | numpy 1.x → 2.x breaks every extension compiled against 1.x |
| conda toolchain | pip-upgrading conda's own stack breaks the environment manager |

Everything else is upgraded as far as the dependency graph allows: the declared
requirements of the installed distributions become pip constraints, so the result is
the newest *self-consistent* environment. "Latest of each" would walk straight past
the exact pins the vendor tested, which is not an upgrade but a different image.

Run `safe_upgrade.py classify` against any image to see the split without changing
anything:

```powershell
Get-Content -Raw projects/metax-runtime/maca-image/safe_upgrade.py |
    docker run -i --rm --entrypoint /opt/conda/bin/python <image> - classify
```

## nvtop

Built from the commit this workspace has run on C550 hosts, with
`-DMETAX_SUPPORT=ON`, following [docs/nvtop-metax.md](../../../docs/nvtop-metax.md).
The compiler and cmake live in a build stage that is discarded, so the shipped image
gains the binary at `/usr/local/bin/nvtop` and three runtime libraries, not a
toolchain. A packaged `/usr/bin/nvtop`, if the base has one, is left in place.

## What the build records inside the image

Under `/sgl-workspace/`, for reading on the GPU host after upload:

- `maca-held.txt` — the MACA SDK packages held before `apt-get upgrade`
- `apt-before.txt`, `apt-after.txt`, `apt-changed.txt` — dpkg versions either side
- `pip-before.txt`, `pip-after.txt`, `pip-changed.txt` — pip versions either side
- `pip-pinned.txt` — the pin verdict and the reason for each package
- `pip-constraints.txt` — the constraints the upgrade actually ran under

## What this does not establish

The PC has no MetaX GPU, so the build verifies imports, that every dependency
conflict left is one a pin explains, and that no pinned package moved. It does not run a kernel. The MACA runtime segfaults on
a deep import here (`mctlassEx`: "get device failed"), which is the absence of a
device, not a defect — so serving, and anything touching a kernel, is first proven by
the smoke gate on the GPU host.

Some of a new SGLang branch's declared pins cannot be satisfied without undoing the
vendor's work: `sglang-kernel` is the clearest case, where the branch asks for a
version MetaX has not published a MACA build of. Those stay as the image has them and
are listed in `pip-pinned.txt`; a missing kernel symbol shows up on the GPU host, not
here.
