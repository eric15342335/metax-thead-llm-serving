"""Test RAM checkpoint copying."""

import io
import shutil
import unittest
import uuid
from pathlib import Path

from ram_stage import copy_to_ram, model_files


class CopyTests(unittest.TestCase):
    """Exercise copying with verification disabled."""

    def test_copy(self) -> None:
        """Copy bytes without hashing or rereading the target."""
        payload = b"checkpoint" * 900000
        target = io.BytesIO()
        self.assertEqual(copy_to_ram(io.BytesIO(payload), target), len(payload))
        self.assertEqual(target.getvalue(), payload)

    def test_nested_partition(self) -> None:
        """Retain relative paths with repeated names while preserving defaults."""
        source = (
            Path(__file__).resolve().parents[1] / ".cache/quality" / uuid.uuid4().hex
        )
        source.mkdir(parents=True)
        try:
            names = [
                "model_index.json",
                "FL2VA/model_index.json",
                "FL2VA/transformer/x",
            ]
            for name in names:
                path = source / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"test")
            self.assertEqual(model_files(source), [source / "model_index.json"])
            self.assertEqual(
                sorted(
                    path.relative_to(source).as_posix()
                    for path in model_files(source, True)
                ),
                sorted(names),
            )
        finally:
            shutil.rmtree(source)


if __name__ == "__main__":
    unittest.main()
