"""Offline checks for kv_spec_report's log and metrics parsing.

$env:PYTHONPATH = (Resolve-Path lib).Path
.venv-benchmark-checks/Scripts/python.exe -m unittest discover -s lib `
    -p "test_kv_spec_report.py"
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import tempfile
import unittest
from pathlib import Path
from typing import Any

import kv_spec_report as kv

LOG = (
    "\n".join(
        [
            "[2026-12-17 01:37:39] server_args={'tp_size': 8, "
            "'cuda_graph_bs_decode': [1, 2, 4, 8, 16, 32], "
            "'speculative_algorithm': 'EAGLE', 'speculative_num_steps': 3, "
            "'speculative_num_draft_tokens': 4, 'speculative_adaptive': True}",
            "[2026-12-17 01:38:53 TP0 PID1] KV Cache is allocated. dtype: torch.int8, "
            "#tokens: 935424, KV size: 5.38 GB",
            "[2026-12-17 01:38:53 TP1 PID2] KV Cache is allocated. dtype: torch.int8, "
            "#tokens: 935424, KV size: 5.38 GB",
            "[2026-12-17 01:38:53 TP0 PID1] KV Cache is allocated. dtype: torch.int8, "
            "#tokens: 935424, KV size: 0.49 GB",
            "[2026-12-17 01:39:19 TP4 PID3] Allocating kv hierarchical KV host pool: "
            "6439168 tokens, 40.80 GB host memory, packed MTP KV layers: "
            "target_layers=11, draft_layers=1, total_layers=12.",
            "[2026-12-17 01:40:35 TP7 PID4] Initialized SharedRAMHiCache "
            "(model:dp0:tp7): max_kv_gb=200.0, extra_shared_gb=48.0, "
            "rank_local_gb=27.0, workers=8, shm_dir=/dev/shm/hicache-l3-shm",
            "[2026-12-17 01:40:35 TP7 PID4] SharedRAMHiCache(tp7): pool kv needs "
            "173.2 GiB shared + 0.0 GiB local; totals 173.2 GiB shared + 8 ranks "
            "x 0.0 GiB local = 173.2 GiB",
            "[2026-12-17 02:00:00 TP0 PID1] Prefill batch, #new-seq: 1, "
            "#new-token: 100, #cached-token: 900, full token usage: 0.00, "
            "#running-req: 0, #queue-req: 0",
            "[2026-12-17 02:00:01 TP0 PID1] Decode batch, #running-req: 1, "
            "#full token: 29696, full token usage: 0.03, accept len: 2.40, "
            "accept rate: 0.70, cuda graph: True, "
            "gen throughput (token/s): 80.00, #queue-req: 0",
            "[2026-12-17 02:00:02 TP0 PID1] Decode batch, #running-req: 1, "
            "#full token: 29696, full token usage: 0.03, accept len: 2.60, "
            "accept rate: 0.80, cuda graph: True, "
            "gen throughput (token/s): 100.00, #queue-req: 0",
            "[2026-12-17 02:00:03 TP0 PID1] Decode batch, #running-req: 40, "
            "#full token: 29696, full token usage: 0.30, accept len: 2.20, "
            "accept rate: 0.60, cuda graph: False, "
            "gen throughput (token/s): 400.00, #queue-req: 0",
        ]
    )
    + "\n"
)

METRICS = """\
# HELP sglang:num_used_tokens Used tokens.
# TYPE sglang:num_used_tokens gauge
sglang:num_used_tokens{model_name="m",tp_rank="0"} 0.0
sglang:num_used_tokens{model_name="m",tp_rank="1"} 7.0
sglang:spec_num_steps{model_name="m",tp_rank="0"} 3.0
sglang:load_back_tokens_total{pool="kv",tp_rank="0"} 112384.0
sglang:load_back_tokens_total{pool="mamba",tp_rank="0"} 76.0
sglang:hicache_dropped_tokens_total{pool="kv",reason="host_pressure",tp_rank="0"} 0.0
sglang:spec_verify_calls_total{engine_type="unified",model_name="m"} 672776.0
"""

# Batch lines in the shape the live GLM-5.3 SGLang log writes them (17 December).
REAL_DECODE = (
    "[2026-12-17 01:42:52 TP0 PID1655155] Decode batch, #running-req: 4, "
    "#full token: 206336, full token usage: 0.22, mamba num: 8, mamba usage: 0.05, "
    "accept len: 2.70, accept rate: 0.57, cuda graph: True, "
    "gen throughput (token/s): 224.02, #queue-req: 0, "
    "est. decode TFLOPS/s (per GPU): 5.10, est. read BW (GB/s per GPU): 5097.58, "
    "est. write BW (GB/s per GPU): 1.16"
)
REAL_PREFILL = (
    "[2026-12-17 01:41:35 TP0 PID1655155] Prefill batch, #new-seq: 1, "
    "#new-token: 34, #cached-token: 0, full token usage: 0.00, mamba usage: 0.01, "
    "#running-req: 0, #queue-req: 0, #pending-token: 0, cuda graph: False, "
    "input throughput (token/s): 1.98, est. prefill TFLOPS/s (per GPU): 0.03"
)


class ParseMetrics(unittest.TestCase):
    """The Prometheus text is read the way the tables need it."""

    def setUp(self) -> None:
        """Parse the sample scrape once for every check in this class."""
        self.samples = kv.parse_series(METRICS)

    def test_comments_are_not_samples(self) -> None:
        """HELP and TYPE lines are not series."""
        names = {name for name, _, _ in self.samples}
        self.assertEqual(
            names,
            {
                "sglang:num_used_tokens",
                "sglang:spec_num_steps",
                "sglang:load_back_tokens_total",
                "sglang:hicache_dropped_tokens_total",
                "sglang:spec_verify_calls_total",
            },
        )

    def test_pick_takes_the_matching_rank_not_the_first_row(self) -> None:
        """A label filter selects the rank, so one rank is never read as another."""
        self.assertEqual(
            kv.pick(self.samples, "sglang:num_used_tokens", tp_rank="1"), 7.0
        )

    def test_pick_returns_none_when_the_build_omits_the_series(self) -> None:
        """A figure this engine does not export stays absent instead of becoming 0."""
        self.assertIsNone(kv.pick(self.samples, "sglang:spec_accept_length"))

    def test_total_sums_only_the_matching_labels(self) -> None:
        """The kv pool's counter excludes the mamba pool's."""
        self.assertEqual(
            kv.total(self.samples, "sglang:load_back_tokens_total", pool="kv"), 112384.0
        )

    def test_total_distinguishes_an_exported_zero_from_an_absent_counter(self) -> None:
        """A real zero reads as 0.0; a missing counter reads as None."""
        self.assertEqual(
            kv.total(
                self.samples,
                "sglang:hicache_dropped_tokens_total",
                reason="host_pressure",
            ),
            0.0,
        )
        self.assertIsNone(kv.total(self.samples, "sglang:evicted_tokens_total"))

    def test_verify_calls_has_no_rank_label(self) -> None:
        """The live server exports one verify-call series with no tp_rank label."""
        self.assertEqual(
            kv.total(self.samples, "sglang:spec_verify_calls_total"), 672776.0
        )
        self.assertIsNone(
            kv.total(self.samples, "sglang:spec_verify_calls_total", tp_rank="0")
        )


class ScanLog(unittest.TestCase):
    """One pass over a log yields the pool sizes, launch settings and batch totals."""

    def setUp(self) -> None:
        """Write the sample log to a temporary folder and scan it once."""
        self.folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.folder)
        self.path = self.folder / "sglang-20261217-013723.log"
        self.path.write_text(LOG, encoding="utf-8")
        self.facts = kv.scan_log(self.path)

    def test_identical_pools_across_ranks_are_recorded_once(self) -> None:
        """Eight ranks reporting one pool give one row, and a second pool its own."""
        self.assertEqual(
            self.facts.l1_pools,
            [
                {"dtype": "torch.int8", "tokens": 935424, "size_gb": 5.38},
                {"dtype": "torch.int8", "tokens": 935424, "size_gb": 0.49},
            ],
        )

    def test_host_and_shared_ram_pools(self) -> None:
        """L2 tokens, its host memory, and the L3 pool and its configuration."""
        self.assertEqual(self.facts.l2_tokens, 6439168)
        self.assertEqual(self.facts.l2_host_gb, 40.80)
        self.assertEqual(self.facts.l3_shared_gib, 173.2)
        self.assertIsNotNone(self.facts.l3_config)
        assert self.facts.l3_config is not None
        self.assertEqual(self.facts.l3_config["shm_dir"], "/dev/shm/hicache-l3-shm")
        self.assertEqual(self.facts.l3_config["max_kv_gb"], 200.0)

    def test_resolved_launch_settings(self) -> None:
        """server_args holds what the engine resolved, not what the flags asked for."""
        self.assertEqual(self.facts.graph_bs, [1, 2, 4, 8, 16, 32])
        self.assertEqual(self.facts.spec_args["speculative_num_steps"], "3")
        self.assertEqual(self.facts.spec_args["speculative_algorithm"], "EAGLE")

    def test_prefill_tokens_are_summed(self) -> None:
        """New and cached prefill tokens accumulate across the whole log."""
        self.assertEqual(self.facts.prefill_batches, 1)
        self.assertEqual(self.facts.new_tokens, 100)
        self.assertEqual(self.facts.cached_tokens, 900)

    def test_a_prefill_running_req_is_not_a_decode_bucket(self) -> None:
        """A Prefill line also carries #running-req; it must not create a bucket."""
        self.assertEqual(sorted(self.facts.decode), [1, 40])

    def test_decode_means_and_peak_per_batch_size(self) -> None:
        """Two samples at one batch size average, and the peak is the larger."""
        rows = {row["batch_size"]: row for row in kv.spec_rows(self.facts)}
        self.assertEqual(rows[1]["samples"], 2)
        self.assertAlmostEqual(rows[1]["accept_len"], 2.5)
        self.assertAlmostEqual(rows[1]["accept_rate"], 0.75)
        self.assertAlmostEqual(rows[1]["mean_throughput"], 90.0)
        self.assertAlmostEqual(rows[1]["peak_throughput"], 100.0)
        self.assertTrue(rows[1]["in_cuda_graph"])

    def test_a_batch_above_the_graph_sizes_is_flagged(self) -> None:
        """A batch past the largest captured size ran without a decode graph."""
        rows = {row["batch_size"]: row for row in kv.spec_rows(self.facts)}
        self.assertFalse(rows[40]["in_cuda_graph"])

    def test_newest_log_is_the_live_one(self) -> None:
        """The newest start is picked by modification time, not by file name."""
        older = self.folder / "sglang-20261216-010101.log"
        older.write_text("", encoding="utf-8")
        os.utime(older, (0, 0))
        self.assertEqual(kv.newest_log(self.folder), self.path)


class BatchFlags(unittest.TestCase):
    """The logged graph flag and acceptance fields decide what a row reports."""

    def scan(self, lines: list[str]) -> dict[int, dict[str, Any]]:
        """Scan a log holding `lines` and key its rows by batch size."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "sglang-1.log")
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            return {row["batch_size"]: row for row in kv.spec_rows(kv.scan_log(path))}

    def test_real_log_lines(self) -> None:
        """Lines copied from the live log parse into one prefill and one decode row."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "sglang-1.log")
            path.write_text(REAL_PREFILL + "\n" + REAL_DECODE + "\n", encoding="utf-8")
            facts = kv.scan_log(path)
        self.assertEqual((facts.prefill_batches, facts.new_tokens), (1, 34))
        row = kv.spec_rows(facts)[0]
        self.assertEqual(row["batch_size"], 4)
        self.assertAlmostEqual(row["accept_len"], 2.70)
        self.assertAlmostEqual(row["mean_throughput"], 224.02)
        self.assertEqual(row["graph_samples"], 1)
        self.assertTrue(row["in_cuda_graph"])

    def test_one_step_outside_the_graph_flags_the_size(self) -> None:
        """A batch size counts as in-graph only when every logged step was."""
        rows = self.scan([REAL_DECODE, REAL_DECODE.replace("True", "False")])
        self.assertEqual(rows[4]["samples"], 2)
        self.assertEqual(rows[4]["graph_samples"], 1)
        self.assertFalse(rows[4]["in_cuda_graph"])

    def test_logged_flag_beats_the_captured_sizes(self) -> None:
        """A step the log says replayed a graph is in-graph whatever the sizes say."""
        rows = self.scan(
            [
                "x server_args={'cuda_graph_bs_decode': [1, 2]}",
                REAL_DECODE,
            ]
        )
        self.assertTrue(rows[4]["in_cuda_graph"])

    def test_without_the_flag_the_captured_sizes_decide(self) -> None:
        """A log without `cuda graph:` falls back to the largest captured size."""
        line = REAL_DECODE.replace("cuda graph: True, ", "")
        rows = self.scan(["x server_args={'cuda_graph_bs_decode': [1, 2]}", line])
        self.assertIsNone(rows[4]["graph_samples"])
        self.assertFalse(rows[4]["in_cuda_graph"])

    def test_spec_off_reports_null_not_zero(self) -> None:
        """A server without speculation logs no accept fields, so the means are null."""
        line = REAL_DECODE.replace("accept len: 2.70, accept rate: 0.57, ", "")
        rows = self.scan([line])
        self.assertIsNone(rows[4]["accept_len"])
        self.assertIsNone(rows[4]["accept_rate"])
        self.assertAlmostEqual(rows[4]["mean_throughput"], 224.02)

    def test_steps_without_accept_fields_do_not_dilute_the_mean(self) -> None:
        """Only the steps that logged `accept len` count towards its mean."""
        line = REAL_DECODE.replace("accept len: 2.70, accept rate: 0.57, ", "")
        rows = self.scan([REAL_DECODE, line])
        self.assertAlmostEqual(rows[4]["accept_len"], 2.70)
        self.assertAlmostEqual(rows[4]["accept_rate"], 0.57)


class Unreachable(unittest.TestCase):
    """A server that refuses the connection still yields a report."""

    def test_refused_connection_reads_as_a_comment(self) -> None:
        """No listener on the port gives a comment line, which parses to no samples."""
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        text = kv.read_metrics(f"http://127.0.0.1:{port}")
        self.assertTrue(text.startswith("# metrics unavailable"))
        self.assertEqual(kv.parse_series(text), [])


class Fields(unittest.TestCase):
    """Batch lines split into fields even where a key holds punctuation."""

    def test_parenthesised_key_survives(self) -> None:
        """`gen throughput (token/s)` keeps its parentheses as one key."""
        parsed = kv.fields(
            "#running-req: 4, gen throughput (token/s): 223.9, cuda graph: True"
        )
        self.assertEqual(parsed["gen throughput (token/s)"], "223.9")
        self.assertEqual(parsed["#running-req"], "4")
        self.assertEqual(parsed["cuda graph"], "True")

    def test_missing_number_is_none_not_zero(self) -> None:
        """An absent or non-numeric field is None, so it cannot skew a mean."""
        self.assertIsNone(kv.number(None))
        self.assertIsNone(kv.number("True"))
        self.assertEqual(kv.number("2.40"), 2.40)


class Shm(unittest.TestCase):
    """How the shared-RAM tier's resident bytes are counted."""

    def test_absent_directory(self) -> None:
        """A folder that is gone, or never named, yields None."""
        self.assertIsNone(kv.shm_bytes("/nonexistent/hicache-l3-shm"))
        self.assertIsNone(kv.shm_bytes(None))


class Shape(unittest.TestCase):
    """The JSON the wrapper renders keeps its documented keys."""

    def test_rows_are_serialisable(self) -> None:
        """Each row round-trips through JSON with the keys the wrapper reads."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "sglang-1.log")
            path.write_text(LOG, encoding="utf-8")
            rows = kv.spec_rows(kv.scan_log(path))
        loaded = json.loads(json.dumps(rows))
        self.assertEqual(
            sorted(loaded[0]),
            [
                "accept_len",
                "accept_rate",
                "batch_size",
                "graph_samples",
                "in_cuda_graph",
                "mean_throughput",
                "peak_throughput",
                "samples",
            ],
        )


if __name__ == "__main__":
    unittest.main()
