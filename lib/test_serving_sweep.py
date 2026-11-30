"""Check reasoning-aware timing and token accounting without inference."""

import concurrent.futures
import io
import json
import unittest
from unittest.mock import patch

import serving_sweep
from prepare_context_cases import RECORDS, context_prompt
from serving_sweep import Capture, percentile, stream_text, summary


class SharedToolTests(unittest.TestCase):
    """One collector serves every model: name, cap and sampler are not hard-coded."""

    def setUp(self) -> None:
        serving_sweep.served_model.cache_clear()
        self.addCleanup(serving_sweep.served_model.cache_clear)

    def test_model_name_comes_from_the_server(self) -> None:
        """The request names whatever model /v1/models reports, asking once."""
        models = json.dumps({"data": [{"id": "model"}]})
        with patch.object(serving_sweep, "fetch", return_value=models) as fetch:
            self.assertEqual(serving_sweep.served_model(), "model")
            body = serving_sweep.request_body("hi", "max", 4096)
        self.assertEqual(body["model"], "model")
        fetch.assert_called_once_with("/v1/models")

    def test_output_cap(self) -> None:
        """Uncapped sends both limits as null; a cap also accepts finish=length."""
        with patch.object(serving_sweep, "served_model", return_value="m"):
            free = serving_sweep.request_body("hi", "low", None)
            capped = serving_sweep.request_body("hi", "max", 4096)
        self.assertEqual(
            (free["max_tokens"], free["max_completion_tokens"]), (None, None)
        )
        self.assertEqual(capped["max_tokens"], 4096)
        self.assertNotIn("max_completion_tokens", capped)
        self.assertEqual(capped["chat_template_kwargs"]["reasoning_effort"], "max")
        self.assertTrue(serving_sweep.accepted("stop", None))
        self.assertFalse(serving_sweep.accepted("length", None))
        self.assertTrue(serving_sweep.accepted("length", 4096))
        self.assertFalse(serving_sweep.accepted("abort", 4096))

    def test_device_sampler_is_the_installed_one(self) -> None:
        """MetaX hosts sample mx-smi, PPU hosts ppu-smi, others neither."""
        with patch("serving_sweep.shutil.which", lambda name: name == "ppu-smi"):
            self.assertEqual(serving_sweep.device_queries()[0][0], "ppu-smi")
        with patch("serving_sweep.shutil.which", return_value=None):
            self.assertEqual(serving_sweep.device_queries(), [])

    def test_record_logs_each_finished_request(self) -> None:
        """Every finished request is one JSON line, in completion order."""
        done: concurrent.futures.Future[dict[str, int]] = concurrent.futures.Future()
        done.set_result({"index": 0})
        log = io.StringIO()
        self.assertEqual(serving_sweep.record([done], log), [{"index": 0}])
        self.assertEqual(log.getvalue(), '{"index": 0}\n')


class StreamTests(unittest.TestCase):
    """Prevent misleading measurements when reasoning precedes final content."""

    def test_reasoning_delta(self) -> None:
        """A reasoning-only delta must count as generated text."""
        self.assertEqual(
            stream_text({"choices": [{"delta": {"reasoning": "thinking"}}]}),
            ("thinking", ""),
        )
        self.assertEqual(stream_text({"choices": [], "usage": {}}), ("", ""))

    def test_summary_counts_usage(self) -> None:
        """Count reasoning tokens and measure first text before final answer."""
        rows = [
            {
                "usage": {"completion_tokens": 100},
                "first_generated_text_seconds": 0.1,
                "elapsed_seconds": 2.0,
                "text_event_seconds": [0.1, 0.2, 0.3],
            }
        ]
        result = summary(rows, 2.0)
        self.assertEqual(result["output_tokens_per_second"], 50.0)
        self.assertEqual(result["first_generated_text_p50_seconds"], 0.1)
        self.assertAlmostEqual(result["text_event_gap_p50_seconds"], 0.1)

    def test_percentile(self) -> None:
        """Small-sample percentiles interpolate consistently."""
        self.assertEqual(percentile([3.0, 1.0], 0.5), 2.0)

    def test_role_only_does_not_start_timing(self) -> None:
        """Role headers are not generated reasoning or answer text."""
        capture = Capture()
        capture.consume({"choices": [{"delta": {"role": "assistant"}}]}, 0.01)
        self.assertEqual(capture.events, [])
        capture.consume({"choices": [{"delta": {"reasoning": "Check"}}]}, 0.2)
        capture.consume({"choices": [{"delta": {"content": "4"}}]}, 0.5)
        self.assertEqual(capture.events, [0.2, 0.5])
        self.assertEqual(capture.first_answer, 0.5)

    def test_retrieval_prompt(self) -> None:
        """All expected records survive insertion at separated archive positions."""
        prompt = context_prompt("TCP standard text.\n", 1000)
        for _, key, value in RECORDS:
            self.assertEqual(prompt.count(f"AUDIT_RECORD {key} = {value}"), 1)


if __name__ == "__main__":
    unittest.main()
