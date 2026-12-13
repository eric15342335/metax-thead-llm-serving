"""Test that sequential success cannot masquerade as four-resident validation."""

import json
import unittest
from typing import Any

from validate_four_long import audit, expected


def rows(overlap: bool) -> list[dict[str, Any]]:
    """Make four synthetic response timelines with known retrieval answers."""
    return [
        {
            "index": index,
            "content": json.dumps(expected(index)),
            "started_unix": 100.0 if overlap else 100.0 + 10 * index,
            "first_generated_text_seconds": 2.0,
            "text_event_seconds": [2.0, 5.0],
            "usage": {"completion_tokens": 10},
        }
        for index in range(4)
    ]


class ValidationTests(unittest.TestCase):
    """Require overlap, correct retrieval, and no preemption."""

    def test_overlapping_pass(self) -> None:
        """Correct concurrent results with matching counters pass."""
        before = 'vllm:num_preemptions_total{x="0"} 0\n'
        before += 'vllm:generation_tokens_total{x="0"} 0\n'
        after = before.replace('total{x="0"} 0', 'total{x="0"} 40', 2)
        after = after.replace(
            'num_preemptions_total{x="0"} 40', 'num_preemptions_total{x="0"} 0'
        )
        self.assertTrue(audit(rows(True), before, after)["passed"])
        self.assertFalse(audit(rows(False), before, after)["passed"])

    def test_preemption_and_wrong_answer_fail(self) -> None:
        """Reject preemption and incorrect retrieval despite successful completion."""
        before = 'vllm:num_preemptions_total{x="0"} 0\n'
        before += 'vllm:generation_tokens_total{x="0"} 0\n'
        after = 'vllm:num_preemptions_total{x="0"} 1\n'
        after += 'vllm:generation_tokens_total{x="0"} 40\n'
        self.assertFalse(audit(rows(True), before, after)["passed"])
        changed = rows(True)
        changed[0]["content"] = "{}"
        self.assertFalse(audit(changed, before, after)["passed"])


if __name__ == "__main__":
    unittest.main()
