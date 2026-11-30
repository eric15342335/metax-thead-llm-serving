"""Test benchmark command generation without accessing GPUs or the network."""

import json
import unittest
from pathlib import Path

from benchmark_suite_20261027 import CASES, Case, command, environment


class BenchmarkCommandTests(unittest.TestCase):
    """Verify real prompts and reproducible request configuration."""

    def test_workloads(self) -> None:
        """Every workload uses real queries with natural stopping."""
        self.assertEqual(len({case.name for case in CASES}), len(CASES))
        for case in CASES:
            with self.subTest(case=case.name):
                args = command(case)
                self.assertEqual(args[:3], ["vllm", "bench", "serve"])
                self.assertEqual(args[args.index("--dataset-name") + 1], "custom")
                self.assertNotIn("--ignore-eos", args)
                self.assertIn("--disable-shuffle", args)
                self.assertIn("--skip-chat-template", args)
                self.assertEqual(args[args.index("--backend") + 1], "openai-chat")
                self.assertEqual(
                    args[args.index("--endpoint") + 1], "/v1/chat/completions"
                )
                self.assertNotIn("--chat-template-kwargs", args)
                self.assertGreater(case.requests, 0)
                self.assertEqual(
                    json.loads(args[args.index("--extra-body") + 1]),
                    {"max_tokens": None, "max_completion_tokens": None},
                )

    def test_invalid_concurrency(self) -> None:
        """Reject a workload that cannot issue its requested concurrency."""
        with self.assertRaises(ValueError):
            command(Case("invalid", 1, 2))

    def test_written_queries(self) -> None:
        """Require enough distinct readable prompts without random padding."""
        path = Path(__file__).with_name("real_queries_20261027.jsonl")
        rows = [
            json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
        ]
        prompts = [row["prompt"] for row in rows]
        self.assertGreaterEqual(len(set(prompts)), max(case.requests for case in CASES))
        for prompt in prompts:
            self.assertIsInstance(prompt, str)
            self.assertGreater(len(prompt.split()), 25)
            self.assertLess(len(prompt), 2500)

    def test_offline_environment(self) -> None:
        """Prevent proxy routing of loopback traffic and model downloads."""
        settings = environment()
        self.assertEqual(settings["HF_HUB_OFFLINE"], "1")
        self.assertEqual(settings["TRANSFORMERS_OFFLINE"], "1")
        self.assertEqual(settings["NO_PROXY"], "127.0.0.1,localhost")


if __name__ == "__main__":
    unittest.main()
