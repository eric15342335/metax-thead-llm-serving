"""Check the benchmark matrix plan without a server."""

import contextlib
import io
import subprocess
import unittest
from unittest.mock import patch

from bench_matrix import (
    context_prompts,
    numbers,
    parse_args,
    server_version,
    short_prompts,
    tool_commit,
)


class PlanTests(unittest.TestCase):
    """Prompts never share a first line, and empty lists skip a stage."""

    def test_server_version_fallback(self) -> None:
        """SGLang identifies itself when the vLLM version endpoint is absent."""
        with patch(
            "bench_matrix.serving_sweep.fetch",
            side_effect=[OSError("missing"), '{"version":"0.5.17"}'],
        ):
            self.assertIn('"server": "SGLang"', server_version())
        for fallback in (OSError("offline"), "{}", "invalid"):
            with patch(
                "bench_matrix.serving_sweep.fetch",
                side_effect=[OSError("missing"), fallback],
            ):
                self.assertIn("missing", server_version())

    def test_numbers(self) -> None:
        """An empty level list is a skipped stage, not an error."""
        self.assertEqual(numbers("1,2,384"), [1, 2, 384])
        self.assertEqual(numbers(""), [])

    def test_prompts_are_distinct(self) -> None:
        """No two requests in or across levels start the same way."""
        prompts = short_prompts(1, 20, 400) + short_prompts(2, 20, 400)
        prompts += context_prompts("archive", 1, 4) + context_prompts("archive", 2, 4)
        self.assertEqual(len(set(prompts)), len(prompts))
        self.assertIn("about 400 words", prompts[0])

    def test_context_needs_source(self) -> None:
        """A context matrix without a source text is refused before any request."""
        with (
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit),
        ):
            parse_args(["--output", "x", "--context-targets", "4000"])

    def test_tool_commit(self) -> None:
        """The checkout's commit, or None where git or a checkout is missing."""
        done = subprocess.CompletedProcess([], 0, stdout="abc123\n")
        with patch("bench_matrix.subprocess.run", return_value=done):
            self.assertEqual(tool_commit(), "abc123")
        with patch("bench_matrix.subprocess.run", side_effect=FileNotFoundError):
            self.assertIsNone(tool_commit())
        failed = subprocess.CalledProcessError(128, "git")
        with patch("bench_matrix.subprocess.run", side_effect=failed):
            self.assertIsNone(tool_commit())


if __name__ == "__main__":
    unittest.main()
