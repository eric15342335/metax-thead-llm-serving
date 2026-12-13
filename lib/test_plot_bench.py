"""Check tables and charts from a synthetic bench_matrix folder."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from plot_bench import (
    concurrency_chart,
    environment,
    main,
    preemptions,
    register_fonts,
    running_cap,
    tokens,
)


def summary(completed: int, tpot: float) -> dict[str, float]:
    """The serving_sweep summary fields plot_bench reads."""
    return {
        "completed": completed,
        "prompt_tokens": 4000 * completed,
        "output_tokens_per_second": 100.0 * completed,
        "request_throughput_per_second": 0.5,
        "first_generated_text_p50_seconds": 0.2,
        "first_generated_text_p95_seconds": 0.3,
        "estimated_tpot_p50_seconds": tpot,
        "estimated_tpot_p95_seconds": tpot * 1.1,
        "request_latency_p50_seconds": 8.0,
        "request_latency_p95_seconds": 9.0,
        "output_limit_reached": completed,
    }


def write(path: Path, text: str) -> None:
    """Create parents, then the file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


class PlotTests(unittest.TestCase):
    """Preemptions, retrieval and both charts come out of one folder."""

    def test_close_concurrency_ticks(self) -> None:
        """Nearby levels stay readable in a full logarithmic sweep: the lower of
        two close points is labelled below it."""
        for levels, rotation, align in (
            ((1, 2), 0, ["center", "center"]),
            ((256, 384), 0, ["center", "left"]),
            ((224, 256), 90, ["center", "center"]),
        ):
            with self.subTest(levels=levels), patch("plot_bench.finish") as finish:
                frame = pd.DataFrame(
                    {
                        "stage": ["short", "short"],
                        "concurrency": levels,
                        "output_tps": [100, 200],
                        "decode_tps": [10, 8],
                    }
                )
                concurrency_chart(frame, Path("unused"), "title", "environment")
                figure = finish.call_args.args[0]
                for axes, lower in zip(figure.axes, (0, 1), strict=True):
                    ticks = axes.get_xticklabels()
                    self.assertEqual([t.get_rotation() for t in ticks], [rotation] * 2)
                    self.assertEqual([t.get_ha() for t in ticks], align)
                    below = axes.texts[lower].get_position() == (0, -12)
                    self.assertEqual(below, levels[1] < levels[0] * 2)
                plt.close(figure)

    def test_running_cap_marks_queued_levels(self) -> None:
        """Levels above the server's running limit get an asterisk and a footnote."""
        with patch("plot_bench.finish") as finish:
            frame = pd.DataFrame(
                {
                    "stage": ["short"] * 3,
                    "concurrency": [64, 128, 256],
                    "output_tps": [100, 200, 210],
                    "decode_tps": [10, 8, 8],
                }
            )
            frame.attrs["running_cap"] = {"": 128}
            concurrency_chart(frame, Path("unused"), "t", "e")
            figure = finish.call_args.args[0]
            texts = [t.get_text() for t in figure.axes[0].texts]
            self.assertEqual([t.endswith("*") for t in texts[:3]], [False, False, True])
            self.assertEqual(
                figure.axes[1].texts[3].get_text(), "256 clients, up to 128 running"
            )
            self.assertIn("runs 128 requests at once", finish.call_args.args[4][-1])
            plt.close(figure)

    def test_overlay_caps_per_series(self) -> None:
        """Two runs draw two lines; only the capped run's levels above its own cap
        get an asterisk, and its footnote names it."""
        with patch("plot_bench.finish") as finish:
            frame = pd.DataFrame(
                {
                    "run": ["A"] * 3 + ["B"] * 2,
                    "stage": ["short"] * 5,
                    "concurrency": [64, 128, 384, 64, 256],
                    "output_tps": [100, 200, 300, 150, 250],
                    "decode_tps": [10, 8, 6, 20, 15],
                }
            )
            frame.attrs["running_cap"] = {"A": None, "B": 128}
            concurrency_chart(frame, Path("unused"), "t", "e")
            figure = finish.call_args.args[0]
            starred = sorted(
                t.get_text() for t in figure.axes[0].texts if "*" in t.get_text()
            )
            self.assertEqual(starred, ["250*"])
            drawn = [ln for ln in figure.axes[0].lines if len(ln.get_xdata())]
            self.assertEqual(len(drawn), 2)  # seaborn adds empty legend proxies
            self.assertEqual(
                [t.get_text() for t in figure.legends[0].get_texts()], ["A", "B"]
            )
            self.assertTrue(finish.call_args.args[4][-1].startswith("* B: Above 128"))
            plt.close(figure)

    def test_four_series(self) -> None:
        """A fourth run gets its own colour and shape; markers still step by 5 px,
        the smallest at the 6 px of three runs."""
        with patch("plot_bench.finish") as finish:
            frame = pd.DataFrame(
                {
                    "run": [run for run in "ABCD" for _ in range(2)],
                    "stage": ["short"] * 8,
                    "concurrency": [1, 64] * 4,
                    "output_tps": [50, 900, 80, 1000, 60, 600, 40, 400],
                    "decode_tps": [60, 15, 90, 16, 97, 11, 58, 7],
                }
            )
            concurrency_chart(frame, Path("unused"), "t", "e")
            figure = finish.call_args.args[0]
            drawn = [ln for ln in figure.axes[0].lines if len(ln.get_xdata())]
            self.assertEqual([ln.get_markersize() for ln in drawn], [21, 16, 11, 6])
            self.assertEqual(len({ln.get_color() for ln in drawn}), 4)
            self.assertEqual(len({ln.get_marker() for ln in drawn}), 4)
            self.assertEqual(len(figure.legends[0].get_texts()), 4)
            plt.close(figure)

    def test_story_ttft_keeps_log_ticks(self) -> None:
        """A story's log TTFT axis keeps decade ticks with no minor labels."""
        with tempfile.TemporaryDirectory() as temp:
            root, out = Path(temp) / "run", Path(temp) / "out"
            for target, ttft in ((4000, 0.4), (64000, 20.0), (262144, 114.0)):
                body = summary(2, 0.02) | {"first_generated_text_p50_seconds": ttft}
                write(root / f"ctx-{target}/c1-summary.json", json.dumps(body))
            with patch("plot_bench.plt.close") as close:
                main(
                    [str(root), "--output", str(out), "--environment", "x"]
                    + ["--context-max-output", "256", "--layout", "story"]
                )
            figure = close.call_args.args[0]
            ttft = figure.axes[0]
            self.assertEqual(ttft.get_yscale(), "log")
            low, high = ttft.get_ylim()
            ticks = [t for t in ttft.get_yticks() if low <= t <= high]
            self.assertEqual(ticks, [1, 10, 100])
            self.assertTrue(
                all(t.get_text() == "" for t in ttft.get_yminorticklabels())
            )
            plt.close(figure)

    def test_ylim_flag(self) -> None:
        """--ylim fixes a metric's range, and bad values are refused."""
        with tempfile.TemporaryDirectory() as temp:
            root, out = Path(temp) / "run", Path(temp) / "out"
            for level in (1, 2):
                body = json.dumps(summary(4 * level, 0.016 * level))
                write(root / f"short/c{level}-summary.json", body)
            args = [str(root), "--output", str(out), "--environment", "x"]
            args += ["--short-max-output", "256"]
            with patch("plot_bench.plt.close") as close:
                main(
                    args + ["--ylim", "output_tps=0,5000", "--ylim", "decode_tps=0,90"]
                )
            total, decode = close.call_args.args[0].axes
            self.assertEqual(total.get_ylim(), (0, 5000))
            self.assertEqual(decode.get_ylim(), (0, 90))
            for bad in ("output_tps=5,1", "latency=0,1", "output_tps=1"):
                with self.assertRaises(SystemExit), patch("sys.stderr"):
                    main(args + ["--ylim", bad])
        with tempfile.TemporaryDirectory() as temp:
            write(Path(temp) / "server_info.json", '{"max_running_requests": 128}')
            self.assertEqual(running_cap(Path(temp)), 128)
            self.assertIsNone(running_cap(Path(temp) / "missing"))

    def test_sglang_retractions_count_once(self) -> None:
        """Replicated TP counters represent one logical retraction event."""
        with tempfile.TemporaryDirectory() as temp:
            prefix = Path(temp) / "c1"
            for side, count in (("before", 3), ("after", 8)):
                text = "".join(
                    'sglang:num_retracted_requests_total{pp_rank="0",'
                    f'tp_rank="{rank}"}} {count}\n'
                    for rank in range(4)
                )
                write(Path(f"{prefix}-{side}.prom"), text)
            self.assertEqual(preemptions(prefix), 5)

    def test_server_metadata(self) -> None:
        """Charts label SGLang and tolerate old failed version probes."""
        manifest = {
            "model": "m",
            "started_unix": 0,
            "server_version": '{"server":"SGLang","version":"0.5.17"}',
        }
        self.assertIn("SGLang 0.5.17", environment(manifest, None))
        self.assertIn("1970-01-01 08:00 UTC+08:00", environment(manifest, None, 8))
        manifest["server_version"] = "<HTTPError 404>"
        self.assertNotIn("vLLM", environment(manifest, None))
        self.assertIn("PPU", environment(manifest, "PPU"))

    def test_missing_preemption_metric(self) -> None:
        """Snapshots from another backend cannot establish zero preemptions."""
        with tempfile.TemporaryDirectory() as temp:
            prefix = Path(temp) / "c1"
            for side in ("before", "after"):
                write(Path(f"{prefix}-{side}.prom"), "sglang:num_retracted_reqs{} 0\n")
            self.assertIsNone(preemptions(prefix))
            for side in ("before", "after"):
                write(
                    Path(f"{prefix}-{side}.prom"),
                    'vllm:num_preemptions_total{engine="0"} 0\n',
                )
            self.assertEqual(preemptions(prefix), 0)

    def test_folder(self) -> None:
        """Two short levels and one context level give two tables and two charts."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "run"
            manifest = {
                "model": "m",
                "server_version": '{"version": "0.28.0"}',
                "started_unix": 0,
                "arguments": {"short_max_output": "512", "context_max_output": "256"},
            }
            write(root / "manifest.json", json.dumps(manifest))
            expected = {"alpha": "RIVER-8427"}
            write(root / "ctx/manifest.json", json.dumps({"expected": expected}))
            for level in (1, 2):
                body = json.dumps(summary(4 * level, 0.016 * level))
                write(root / f"short/c{level}-summary.json", body)
            case = root / "ctx-4000"
            write(case / "c1-summary.json", json.dumps(summary(2, 0.02)))
            metric = 'vllm:num_preemptions_total{engine="0"} '
            write(case / "c1-before.prom", metric + "3.0\n")
            write(case / "c1-after.prom", metric + "5.0\n")
            answers = [
                {"content": "RIVER-8427", "finish_reason": "stop"},
                {"content": "{}", "finish_reason": "stop"},
                {"content": "", "finish_reason": "length"},  # cut off: not scored
            ]
            write(case / "c1-requests.jsonl", "\n".join(map(json.dumps, answers)))
            main([str(root), "--output", str(Path(temp) / "out"), "--environment", "x"])
            text = (Path(temp) / "out/tables.md").read_text(encoding="utf-8")
            self.assertIn("| 1/2 | 2 |", text)
            self.assertIn("| 62.5 |", text)
            for name in ("concurrency.png", "context.svg"):
                self.assertTrue((Path(temp) / "out" / name).stat().st_size > 0)
        self.assertEqual([tokens(4000), tokens(1_000_000)], ["4K", "1M"])

    def test_story_layout_and_font(self) -> None:
        """A story is one 1440 x 2560 PNG; a font folder puts its family first."""
        # matplotlib keeps registered font files open, which Windows cannot delete
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
            root, out, fonts = Path(temp) / "run", Path(temp) / "out", Path(temp) / "f"
            for level in (1, 2):
                body = json.dumps(summary(4 * level, 0.016 * level))
                write(root / f"short/c{level}-summary.json", body)
            fonts.mkdir()
            dejavu = Path(mpl.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"
            shutil.copy(dejavu, fonts)
            self.assertEqual(register_fonts(fonts), ["DejaVu Sans"])
            main(
                [str(root), "--output", str(out), "--environment", "x"]
                + ["--short-max-output", "256", "--layout", "story"]
                + ["--font-dir", str(fonts)]
            )
            self.assertEqual(
                plt.imread(out / "concurrency.png").shape[:2], (2560, 1440)
            )
            with self.assertRaises(ValueError):
                register_fonts(root)

    def test_folder_without_manifest(self) -> None:
        """glm-bench.sh folders (ctx<N>-c<C>, no manifest) need the caps as flags."""
        with tempfile.TemporaryDirectory() as temp:
            root, out = Path(temp) / "run", Path(temp) / "out"
            write(root / "short/c1-summary.json", json.dumps(summary(8, 0.027)))
            write(root / "ctx4000-c2/c2-summary.json", json.dumps(summary(4, 0.03)))
            args = [str(root), "--output", str(out), "--short-max-output", "256"]
            for incomplete in ([], ["--environment", "x"]):  # no env; no context cap
                with self.assertRaises(SystemExit), patch("sys.stderr"):
                    main(args + incomplete)
            main(args + ["--environment", "x", "--context-max-output", "256"])
            text = (out / "tables.md").read_text(encoding="utf-8")
            self.assertIn("| 4,000 | 2 |", text)
            self.assertTrue((out / "context.png").stat().st_size > 0)


if __name__ == "__main__":
    unittest.main()
