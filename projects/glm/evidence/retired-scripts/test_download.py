"""Check interrupted-transfer recovery without network access or file cleanup."""

import hashlib
import unittest
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

import download


class DownloadTests(unittest.TestCase):
    """Preserve test files under the local quality cache."""

    def test_short_transfer_resumes(self) -> None:
        """A short HTTP body resumes at its saved offset and passes SHA256."""
        root = Path(".cache/quality/download-tests") / uuid.uuid4().hex
        root.mkdir(parents=True)
        row: download.ManifestRow = {
            "Path": "weights.bin",
            "Type": "blob",
            "Size": 4,
            "Revision": "pinned",
            "Sha256": hashlib.sha256(b"abcd").hexdigest(),
        }
        first, second = MagicMock(), MagicMock()
        first.status = second.status = 206
        first.headers = {"Content-Range": "bytes 0-1/4"}
        second.headers = {"Content-Range": "bytes 2-3/4"}
        first.read.side_effect = [b"ab", b""]
        second.read.side_effect = [b"cd", b""]
        opener = MagicMock()
        opener.open.return_value.__enter__.side_effect = [first, second]
        with (
            patch.object(download, "MODEL", root),
            patch("download.urllib.request.build_opener", return_value=opener),
            patch("download.time.sleep") as sleep,
        ):
            self.assertEqual(download.download(row), "weights.bin")
            self.assertEqual((root / "weights.bin").read_bytes(), b"abcd")
            self.assertEqual(
                opener.open.call_args_list[1].args[0].get_header("Range"), "bytes=2-"
            )
            sleep.assert_called_once_with(30)
            row["Sha256"] = "incorrect"
            with self.assertRaisesRegex(AssertionError, "Integrity failure"):
                download.download(row)


if __name__ == "__main__":
    unittest.main()
