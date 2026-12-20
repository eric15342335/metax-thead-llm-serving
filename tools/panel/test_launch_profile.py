"""Tests for recovering the deployed dsctl profile behind an API model alias."""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import launch_profile


class LaunchProfileTests(unittest.TestCase):
    """Match live engine processes to dsctl records without trusting API aliases."""

    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp(prefix="launch-profile-"))
        self.addCleanup(shutil.rmtree, str(self.root))
        (self.root / "logs").mkdir()
        (self.root / "models").mkdir()

    def _write_launch(
        self,
        engine: str,
        profile: str,
        pid: int,
        mtimes: tuple[float, float] = (1000.0, 1000.0),
    ) -> None:
        """Create a dsctl model, PID record and log; mtimes are (log, PID)."""
        (self.root / "models" / f"{profile}.env").write_text(
            "MODEL=test\n", encoding="utf-8"
        )
        pid_file = self.root / "logs" / f"{engine}-{profile}.pid"
        pid_file.write_text(f"{pid}\n", encoding="utf-8")
        os.utime(pid_file, (mtimes[1], mtimes[1]))
        log = self.root / "logs" / f"{engine}-20{int(mtimes[0])}.log"
        log.write_text("ready\n", encoding="utf-8")
        os.utime(log, (mtimes[0], mtimes[0]))

    def _run(
        self,
        argv: dict[int, list[str]],
        *,
        stdout: dict[int, str] | None = None,
        dead: frozenset[int] = frozenset(),
    ) -> str | None:
        """Run the real matcher against fake /proc and given process argv."""
        fds = stdout or {}

        def kill(pid: int, _signal: int) -> None:
            """Pretend only the listed PIDs have exited."""
            if pid in dead:
                raise ProcessLookupError(pid)

        def read_bytes(path: Path) -> bytes:
            """Serve the engine argv for the requested /proc PID directory."""
            parts = argv.get(int(path.parent.name), [])
            return b"\x00".join(part.encode("utf-8") for part in parts) + b"\x00"

        def readlink(target: str) -> str:
            """Return the configured stdout target or report no redirection."""
            pid = int(target.split("/")[2])
            if pid not in fds:
                raise OSError("not redirected")
            return fds[pid]

        with (
            mock.patch.object(os, "kill", side_effect=kill),
            mock.patch.object(Path, "read_bytes", read_bytes),
            mock.patch.object(os, "readlink", side_effect=readlink),
        ):
            return launch_profile.read_launch_profile(base=str(self.root))

    def test_manual_server_without_dsctl_record_has_no_profile(self) -> None:
        """A live server with no dsctl PID file stays unidentified."""
        argv = {4321: ["python", "-m", "sglang.launch_server", "--port", "8000"]}
        self.assertIsNone(self._run(argv))

    def test_each_engine_argv_returns_its_live_profile(self) -> None:
        """dsctl launches of vLLM, SGLang and diffusion resolve to their profiles."""
        cases = [
            ("vllm", ["/opt/engine/bin/vllm", "serve", "/model"], "sample-vllm"),
            ("sglang", ["python", "-m", "sglang.launch_server"], "sample-sglang"),
            ("diffusion", ["python", "-m", "sglang.multimodal_gen"], "sample-diff"),
        ]
        for engine, args, profile in cases:
            with self.subTest(engine=engine):
                self._write_launch(engine, profile, 501)
                self.assertEqual(self._run({501: args}), profile)

    def test_stdout_redirection_tracks_long_running_launch(self) -> None:
        """A long-running engine is matched by its open stdout log, not mtimes."""
        profile = "sample-long-running"
        log = self.root / "logs" / "sglang-201000.log"
        self._write_launch("sglang", profile, 502, (1000.0, 5000.0))
        argv = {502: ["python", "-m", "sglang.launch_server"]}
        self.assertIsNone(self._run(argv))
        self.assertEqual(self._run(argv, stdout={502: str(log)}), profile)

    def test_stale_foreign_or_unrecorded_engine_is_ignored(self) -> None:
        """Old logs, dead PIDs and a manual process at the recorded PID fall back."""
        profile = "sample-stale"
        argv = ["python", "-m", "sglang.launch_server"]
        self._write_launch("sglang", profile, 503, (1016.0, 1000.0))
        self.assertIsNone(self._run({503: argv}))
        self.assertIsNone(self._run({503: argv}, dead=frozenset({503})))
        self.assertIsNone(
            self._run({503: ["python", "-m", "http.server", "--bind", "8000"]})
        )

    def test_record_without_matching_model_profile_is_ignored(self) -> None:
        """A PID file naming a removed profile is not reported."""
        self._write_launch("sglang", "removed-profile", 504)
        (self.root / "models" / "removed-profile.env").unlink()
        argv = {504: ["python", "-m", "sglang.launch_server"]}
        self.assertIsNone(self._run(argv))

    def test_live_launch_with_latest_log_wins(self) -> None:
        """If two recorded engines are live, the most recent launch wins."""
        argv: dict[int, list[str]] = {}
        for pid, profile, mtime in [
            (505, "older-profile", 1000.0),
            (506, "newer-profile", 2000.0),
        ]:
            self._write_launch("sglang", profile, pid, (mtime, mtime))
            argv[pid] = ["python", "-m", "sglang.launch_server"]
        self.assertEqual(self._run(argv), "newer-profile")

    def test_remote_probe_embeds_only_helpers_and_compiles(self) -> None:
        """The SSH probe carries its helpers once and no module-only wrapper."""
        script = launch_profile.REMOTE_STATUS_SCRIPT
        compile(script, "status_probe", "exec")
        self.assertNotIn("__LAUNCH_PROFILE__", script)
        self.assertNotIn("_STATUS_PROBE", script)
        self.assertNotIn("Path(__file__)", script)
        self.assertEqual(script.count("def read_launch_profile("), 1)
        self.assertEqual(script.count("def read_int("), 2)


if __name__ == "__main__":
    unittest.main()
