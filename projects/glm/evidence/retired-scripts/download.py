"""Download the image-pinned checkpoint; preserve every partial file."""

import concurrent.futures
import hashlib
import http.client
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import TypedDict, cast


class ManifestRow(TypedDict):
    """Pinned ModelScope file metadata."""

    Path: str
    Type: str
    Size: int
    Revision: str
    Sha256: str


ROOT = Path("/root/glm-ppu-validation")
MODEL = Path(
    "$MODEL_STORE/"
    "glm-5.3-flash-w8a8-int8"
)
BASE = (
    "https://www.modelscope.cn/api/v1/models/"
    "T-HEAD/GLM-5.3-Flash-Quant-W-INT8-PerChannel-A-INT8-PerToken/repo/"
)


def download(row: ManifestRow) -> str:
    """Resume a file with bounded retries, then verify its checksum."""
    name = row["Path"]
    path = MODEL / name
    assert (
        row["Type"] == "blob"
        and not Path(name).is_absolute()
        and ".." not in Path(name).parts
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    size = row["Size"]
    for attempt in range(100):
        try:
            offset = path.stat().st_size if path.exists() else 0
            assert offset <= size, f"Oversized file: {name}"
            if offset < size:
                url = (
                    BASE
                    + "?"
                    + urllib.parse.urlencode(
                        {"Revision": row["Revision"], "FilePath": name}
                    )
                )
                request = urllib.request.Request(
                    url,
                    headers={
                        "Range": f"bytes={offset}-",
                        "Accept-Encoding": "identity",
                    },
                )
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open(request, timeout=90) as response:
                    assert (response.status == 200 and offset == 0) or (
                        response.status == 206
                        and response.headers.get("Content-Range", "").startswith(
                            f"bytes {offset}-"
                        )
                    ), "Unexpected range response"
                    with path.open("ab") as output:
                        while block := response.read(8 * 1024 * 1024):
                            output.write(block)
            if path.stat().st_size < size:
                raise OSError(f"Incomplete transfer: {name}")
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                while block := stream.read(8 * 1024 * 1024):
                    digest.update(block)
            assert (
                path.stat().st_size == size and digest.hexdigest() == row["Sha256"]
            ), f"Integrity failure: {name}"
            print(json.dumps({"verified": name, "bytes": size}), flush=True)
            return name
        except (OSError, http.client.IncompleteRead) as exc:
            print(
                json.dumps(
                    {"transfer_retry": name, "attempt": attempt + 1, "error": str(exc)}
                ),
                flush=True,
            )
            if attempt == 99:
                raise
            time.sleep(min(30 * (attempt + 1), 300))
    raise RuntimeError(name)


def main() -> None:
    """Verify the complete pinned checkpoint before writing its receipt."""
    rows = cast(
        list[ManifestRow],
        json.loads((ROOT / "manifest.json").read_text())["Data"]["Files"],
    )
    rows = [row for row in rows if row["Type"] == "blob"]
    assert len(rows) == 72 and sum(row["Size"] for row in rows) == 328697665988
    print(
        json.dumps(
            {
                "started": time.time(),
                "files": len(rows),
                "bytes": sum(row["Size"] for row in rows),
            }
        ),
        flush=True,
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        verified = list(pool.map(download, rows))
    (ROOT / "download-complete.json").write_text(
        json.dumps(
            {
                "verified": verified,
                "finished": time.time(),
                "all_sha256_verified": True,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
