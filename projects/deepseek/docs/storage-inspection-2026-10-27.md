# Read-only storage inspection — 27 October 2026

Inspected around 00:39 HKT. User notice requires image size adjustment by 2026-10-27 23:57:21 (assumed platform HKT/CST). No remote model files moved, copied, deleted, or reconfigured. No shared directory contents inspected. SSH closed after inspection.

## Direct instance evidence

- `/root/deepseek-w8a8/model` resolves to `/`, filesystem `overlay`, rather than a persistent storage mount.
- Model directory allocated size: 297,384,751,104 bytes, approximately 276.96 GiB. Previously verified checkpoint tensor payload: 297,368,500,848 bytes.
- `/root` total allocated size: 298,567,299,072 bytes, approximately 278.06 GiB.
- `/root/.cache`: 206,811,136 bytes, approximately 197.23 MiB. Main items: pycache 128 MiB and pip 70 MiB. Cache cleanup alone cannot materially resolve the checkpoint-sized image problem.
- `df /root`: overlay 3.5 TiB capacity, 501 GiB used, 2.8 TiB available. These are filesystem capacity figures, not the user's storage quota or image-save allowance.
- Mount table contains exactly two `<storage-root>` persistent storage mounts: the prohibited project-public mount `$FORBIDDEN`, and tenant public mount `<shared-store>`. Both report filesystem type `storage`, rw,noatime. Mount metadata was read; neither mount's contents were accessed.
- No personal persistent mount appears. Login banner explicitly says personal global storage quota is not assigned and asks the user to contact the tenant administrator. This is current platform-injected guidance, not an authenticated quota API response.
- Banner describes tenant global public storage as shared storage and says to confirm directory conventions with the relevant team before use. Root privileges and an rw mount do not grant organizational authorization to place personal data there.
- Standard quota and cloudstor command lookups returned no tool. No writable quota test was attempted.
- `/etc/<platform>/banner.py` explicitly documents that mounted dataset paths are not committed into images. Its metadata variable INSTANCE_EXTRA_INFO is absent in this SSH shell, so no additional assigned personal path could be obtained from it.

## Conclusion and proposed action, not executed

The checkpoint on overlay is the dominant new image burden. Moving storage off the container writable layer is technically appropriate, but there is presently no confirmed authorized personal destination. Request a personal persistent mount with at least 350–400 GB free quota for the current checkpoint and modest headroom; 500 GB or more is preferable if retaining another checkpoint. Alternatively obtain explicit staff permission and an exact designated tenant-public destination. Do not invent a global_user path or use project public storage.

After destination approval and separate authorization for migration: copy the checkpoint while preserving the source; verify each file against the existing pinned SHA256 manifest; adjust the launcher/model and cache paths; then have the user manually remove only the inspected original personal files under /root if image reduction requires it. Copying alone will not shrink the image. A symlink or bind mount placed over the original directory would hide the old data without removing its layer bytes. If an earlier saved base image already contains model weights, a fresh environment-only image may be necessary to avoid carrying those immutable layer bytes.

Before the notice deadline, ask the administrator for storage allocation, the actual image-size limit, permitted migration destination, and a deadline extension if allocation cannot happen in time. Do not assume stopping the instance safely persists /root; its banner warns otherwise. Preserve checkpoint before any destructive lifecycle operation.

## Sources and limits

Primary evidence is the running instance mount table, disk usage, login guidance, and installed platform banner source. Docker's official documentation explains that volumes live outside the writable layer, do not increase container size, and mounting over existing files obscures them: https://docs.docker.com/engine/storage/volumes/ . Public search did not establish a Fudan-specific official quota policy or exact image-save limit. Generic community path examples were not treated as proof of this tenant's permissions or actual paths.

## Tenant-public layout — 27 October 2026
Explicit user request authorized read-only top-level inspection of <shared-store>. Directory exists, mode drwxrwxrwx, root:root. Exactly three top-level directories: <colleague> (0755), pip_cache (0755), zhangzerui (0755), all UID/GID 0. No descendants or file contents inspected; ownership of named directories not inferred from Unix UID. Project-public contents not accessed. Two CloudStor_fs mounts confirmed as previously documented. No changes; SSH closed.