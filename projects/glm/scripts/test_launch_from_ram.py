"""Check the RAM-only exception without requiring a Linux accelerator host."""

import argparse
import json
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock, patch

import launch_from_ram as launcher


class RamGuardTests(unittest.TestCase):
    """Check keeper identity, launch flags, and disabled model verification."""

    def test_keeper_identity(self) -> None:
        """Accept only a live keeper for the intended RAM directory and source."""
        root = launcher.ROOT.absolute()
        ram = root / "model-ram-test"
        command = b"\0".join(
            value.encode()
            for value in (str(root / "ram_stage.py"), str(ram), launcher.SOURCE)
        )
        with (
            patch.object(launcher, "ROOT", root),
            patch.object(Path, "read_text", return_value=json.dumps({"pid": 123})),
            patch.object(Path, "read_bytes", return_value=command) as read_bytes,
            patch("launch_from_ram.os.kill"),
        ):
            launcher.check_keeper(ram)
            custom_source = f"{launcher.SOURCE}-v2"
            read_bytes.return_value = b"\0".join(
                value.encode()
                for value in (str(root / "ram_stage.py"), str(ram), custom_source)
            )
            launcher.check_keeper(ram, custom_source)
            read_bytes.return_value = b"wrong source"
            with self.assertRaisesRegex(ValueError, "keeper command"):
                launcher.check_keeper(ram)

    def test_benchmark_profile_flags(self) -> None:
        """The plain launch adds nothing; the benchmark profile adds both flags."""
        self.assertEqual(launcher.extra_flags(None, False), [])
        self.assertEqual(
            launcher.extra_flags(0.86, True),
            ["--mem-fraction-static", "0.86", "--enable-metrics"],
        )

    def test_four_device_guard(self) -> None:
        """All image checks must be present before changing their device count."""
        source = (
            'checks = """torch.cuda.device_count()==8; for i in range(8);\n'
            '"visible_ppus":8; '
            "'--expected-devices', '8'; '--expected-devices', '8'\"\"\"\n"
        )
        path = Path("launcher.py")
        with patch.object(Path, "read_text", return_value=source) as read_text:
            module = launcher.four_device_launcher(path)
            checks = module.__dict__["checks"]
            self.assertIn("torch.cuda.device_count()==4", checks)
            self.assertEqual(checks.count("'--expected-devices', '4'"), 2)
            read_text.return_value = source.replace("range(8)", "range(7)")
            with self.assertRaisesRegex(ValueError, "Unexpected image launcher guard"):
                launcher.four_device_launcher(path)

    def test_skipped_binding_is_labeled(self) -> None:
        """The binding record states that model file verification is disabled."""
        tools = ModuleType("tools")
        write = MagicMock()
        tools.__dict__["write"] = write
        launcher.skip_model_binding(tools)
        tools.__dict__["model_binding"]("attempt", "source", "ram", "8000", "receipt")
        record = write.call_args.args[1]
        self.assertEqual(record["model_file_verification"], "disabled")

    def test_patch_launcher_command(self) -> None:
        """TP size and served model name overrides rewrite the launcher flags."""
        dummy = ModuleType("dummy")
        dummy.__dict__["command"] = lambda: [
            "python",
            "--tp-size",
            "8",
            "--served-model-name",
            "model",
        ]
        args = argparse.Namespace(
            mem_fraction_static=0.9,
            enable_metrics=True,
            server_arg=["--max-running-requests", "16"],
            tp_size=4,
            served_model_name="glm-5.3-flash-w8a8-int8-v2",
        )
        launcher.patch_launcher_command(dummy, args)
        self.assertEqual(
            dummy.__dict__["command"](),
            [
                "python",
                "--tp-size",
                "4",
                "--served-model-name",
                "glm-5.3-flash-w8a8-int8-v2",
                "--mem-fraction-static",
                "0.9",
                "--enable-metrics",
                "--max-running-requests",
                "16",
            ],
        )


if __name__ == "__main__":
    unittest.main()
