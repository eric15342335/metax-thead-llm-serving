"""Turn bench_matrix.py output folders into markdown tables and seaborn charts.

Reads c<N>-summary.json, the .prom snapshots (preemptions) and, when present, the
per-request records (retrieval answers). Writes tables.md, concurrency.png and
context.png into --output. Runs on the PC; needs no server.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import textwrap
from collections.abc import Callable, Iterable
from datetime import datetime, timedelta, timezone
from itertools import pairwise, product
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.text import Annotation, Text
from matplotlib.ticker import LogLocator, MaxNLocator, NullFormatter, StrMethodFormatter

mpl.use("Agg")

# Reference palette from the dataviz skill (dark mode), validated for three series.
SERIES = ("#3987e5", "#d95926", "#199e70")
SURFACE, INK, MUTED, GRID = "#1a1a19", "#f0efec", "#c3c2b7", "#2c2c2a"
FONTS = ["Inter", "Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"]
# Source Sans 3 (SIL OFL) unpacked here is the default face: it has tabular lining
# figures, so the value labels line up. The folder is git-ignored, and charts drawn
# without it fall back to FONTS, which changes the type but no number.
FONT_CACHE = Path(__file__).resolve().parent.parent / ".cache" / "fonts"
# Instagram Stories image, from Meta's Ads Guide: 9:16 at 1440 x 2560 px, with about
# 14% at the top and 6% at each side kept free of text.
# https://www.facebook.com/business/ads-guide/update/image/instagram-story
# The guide keeps 35% free at the bottom, where an ad shows its call-to-action. These
# charts are posted as ordinary Stories, so only 15% is kept for the reply bar: a
# design choice to check in the Story viewer, not a published figure.
STORY_INCHES = (7.2, 12.8)  # 1440 x 2560 at the 200 dpi every chart is saved at
STORY_TOP, STORY_BOTTOM, STORY_SIDE = 0.14, 0.15, 0.06
PREEMPTIONS = re.compile(r"^vllm:num_preemptions_total\{[^}]*\} ([0-9.e+]+)$", re.M)
# SGLang replicates this counter across tensor/pipeline ranks; count rank zero.
RETRACTIONS = re.compile(
    r"^sglang:num_retracted_requests_total\{"
    r'(?=[^}]*\btp_rank="0")(?=[^}]*\bpp_rank="0")'
    r"[^}]*\} ([0-9.e+]+)$",
    re.M,
)
# Chart footnotes. The metric definitions are those of serving_sweep.py: total output
# matches SGLang bench_serving's output_throughput; per-request decode is this
# workspace's own figure, so the chart says how it is derived.
TOTAL_NOTE = (
    "Total output = all output tokens ÷ the level's wall-clock time. That time "
    "includes time to first token, queueing, and the last requests finishing. "
    "SGLang bench_serving calls this output_throughput."
)
DECODE_NOTE = (
    "Per-request decode = 1 ÷ median TPOT. TPOT is a request's time from first to "
    "last streamed text ÷ (output tokens − 1). It excludes time to first token."
)
SUM_NOTE = (
    "Total output does not equal clients times per-request decode. That product "
    "ignores differences between requests and changes in how many requests are active."
)
TTFT_NOTE = (
    "Time to first token = time until the first streamed text, reasoning or answer."
)
CLIENTS = "Concurrent clients (log scale)"
# A thin line from a moved label back to its point.
LEADER = {
    "arrowstyle": "-",
    "color": MUTED,
    "linewidth": 0.8,
    "shrinkA": 1,
    "shrinkB": 5,
}
YLIM_COLUMNS = ("output_tps", "decode_tps", "ttft_p50")


def preemptions(prefix: Path) -> int | None:
    """vLLM preemption or SGLang retraction counter change across one case."""
    counts = []
    for side in ("before", "after"):
        path = Path(f"{prefix}-{side}.prom")
        if not path.exists():
            return None
        text = path.read_text("utf-8")
        values = PREEMPTIONS.findall(text) or RETRACTIONS.findall(text)
        if not values:
            return None
        counts.append(sum(map(float, values)))
    return round(counts[1] - counts[0])


def retrieval(prefix: Path, expected: dict[str, str]) -> str:
    """'correct/finished': answers holding every expected value, out of the requests
    that stopped on their own; one cut off by the token cap gave no answer to score.
    '' when unknown."""
    path = Path(f"{prefix}-requests.jsonl")
    if not expected or not path.exists():
        return ""
    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    done = [row for row in rows if row["finish_reason"] == "stop"]
    good = sum(all(v in row["content"] for v in expected.values()) for row in done)
    return f"{good}/{len(done)}"


def rows_for(
    folder: Path, stage: str, expected: dict[str, str]
) -> Iterable[dict[str, Any]]:
    """One row per concurrency level of one stage."""
    for path in sorted(folder.glob("c*-summary.json")):
        level = int(path.name[1:].split("-")[0])
        data = json.loads(path.read_text("utf-8"))
        prefix = folder / f"c{level}"
        tpot = data["estimated_tpot_p50_seconds"]
        yield {
            "stage": stage,
            "concurrency": level,
            "requests": data["completed"],
            "prompt_tokens": data["prompt_tokens"] / data["completed"],
            "output_tps": data["output_tokens_per_second"],
            "request_rate": data["request_throughput_per_second"],
            "ttft_p50": data["first_generated_text_p50_seconds"],
            "ttft_p95": data["first_generated_text_p95_seconds"],
            "tpot_p50_ms": tpot * 1000,
            "tpot_p95_ms": data["estimated_tpot_p95_seconds"] * 1000,
            "decode_tps": 1 / tpot,
            "latency_p50": data["request_latency_p50_seconds"],
            "latency_p95": data["request_latency_p95_seconds"],
            "capped": data["output_limit_reached"],
            "preemptions": preemptions(prefix),
            "retrieval": retrieval(prefix, expected),
        }


def load(folders: list[Path], series: list[str] | None = None) -> pd.DataFrame:
    """All stages of all given bench_matrix output folders. With SERIES, one label
    per folder, the "run" column keeps each folder apart; without, it is ""."""
    rows: list[dict[str, Any]] = []
    for index, root in enumerate(folders):
        run = series[index] if series else ""
        manifest = root / "ctx" / "manifest.json"
        expected = (
            json.loads(manifest.read_text("utf-8"))["expected"]
            if manifest.exists()
            else {}
        )
        # bench_matrix names context stages ctx-<N>; glm-bench.sh used ctx<N>-c<C>
        for folder in sorted(p for p in root.iterdir() if p.is_dir()):
            if folder.name == "short" or folder.name.startswith("ctx"):
                rows += (
                    {"run": run} | row
                    for row in rows_for(folder, folder.name, expected)
                )
    if not rows:
        raise ValueError("no c<N>-summary.json under " + ", ".join(map(str, folders)))
    frame: pd.DataFrame = pd.DataFrame(rows)  # the stubs type this call as Any
    return frame


def markdown(frame: pd.DataFrame, columns: dict[str, tuple[str, str]]) -> str:
    """A GitHub table; COLUMNS maps field to (header, format spec)."""
    lines = [
        "| " + " | ".join(header for header, _ in columns.values()) + " |",
        "| " + " | ".join("---:" for _ in columns) + " |",
    ]
    for _, row in frame.iterrows():
        cells = [
            "" if pd.isna(row[key]) else format(row[key], spec)
            for key, (_, spec) in columns.items()
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def cap_note(cap: int) -> str:
    """Why levels above the server's running limit flatten: queueing, not hardware."""
    return (
        f"* Above {cap} clients, the server runs {cap} requests at once "
        f"(--max-running-requests {cap}) and queues the rest. That limit flattens "
        "total output. This run cannot show whether the hardware saturates. "
        "Queued requests' time to first token includes their wait."
    )


def running_cap(folder: Path) -> int | None:
    """max_running_requests from a saved SGLang /get_server_info dump, if any."""
    for name in ("server-info.json", "server_info.json"):
        path = folder / name
        if path.exists():
            cap = json.loads(path.read_text("utf-8")).get("max_running_requests")
            return int(cap) if cap else None
    return None


def cap_notes(short: pd.DataFrame, caps: dict[str, int | None]) -> list[str]:
    """cap_note for each run that has levels above its own running limit; CAPS maps
    the "run" label to that limit. Several runs: the note names its run."""
    named = short.run.nunique() > 1
    return [
        cap_note(cap).replace("* ", f"* {run}: ", 1) if named else cap_note(cap)
        for run, cap in caps.items()
        if cap and (short[short.run == run].concurrency > cap).any()
    ]


def tables(frame: pd.DataFrame) -> str:
    """Short-prompt sweep, then the context matrix; the cap notes use
    frame.attrs["running_cap"], a limit per run."""
    order = ["run", "concurrency"]
    short = frame[frame.stage == "short"].sort_values(order)
    context = frame[frame.stage != "short"].sort_values(["prompt_tokens"] + order)
    shared = ({"run": ("Run", "s")} if frame.run.nunique() > 1 else {}) | {
        "concurrency": ("Clients", "d"),
        "requests": ("Requests", "d"),
    }
    timing = {
        "ttft_p50": ("TTFT p50 (s)", ".2f"),
        "ttft_p95": ("TTFT p95 (s)", ".2f"),
        "tpot_p50_ms": ("TPOT p50 (ms)", ".1f"),
        "decode_tps": ("1 / TPOT p50 (tok/s)", ".1f"),
    }
    text = "## Short prompts\n\n" + markdown(
        short,
        shared
        | {"output_tps": ("Output tok/s", ",.0f"), "request_rate": ("Req/s", ".2f")}
        | timing
        | {
            "tpot_p95_ms": ("TPOT p95 (ms)", ".1f"),
            "latency_p50": ("Latency p50 (s)", ".1f"),
            "preemptions": ("Preemptions / retractions", ".0f"),
        },
    )
    text += "\n" + " ".join((TOTAL_NOTE, DECODE_NOTE, SUM_NOTE)) + "\n"
    for note in cap_notes(short, frame.attrs.get("running_cap") or {}):
        text += "\n\\" + note + "\n"
    if not context.empty:
        text += "\n## Long context\n\n" + markdown(
            context,
            {"prompt_tokens": ("Prompt tokens", ",.0f")}
            | shared
            | timing
            | {
                "output_tps": ("Output tok/s", ",.0f"),
                "retrieval": ("Correct / finished", "s"),
                "preemptions": ("Preemptions / retractions", ".0f"),
            },
        )
    return text


def register_fonts(directory: Path | None) -> list[str]:
    """Add the .otf and .ttf files under DIRECTORY to matplotlib; return their families.
    Without DIRECTORY, read FONT_CACHE, and return nothing when it holds no fonts."""
    default = directory is None
    directory = directory or FONT_CACHE
    paths = (
        sorted(p for p in directory.rglob("*") if p.suffix.lower() in {".otf", ".ttf"})
        if directory.is_dir()
        else []
    )
    if not paths:
        if default:
            return []
        raise ValueError(f"no .otf or .ttf files in {directory}")
    for path in paths:
        font_manager.fontManager.addfont(str(path))
    names = (font_manager.FontProperties(fname=str(p)).get_name() for p in paths)
    return list(dict.fromkeys(names))


def style(fonts: list[str] | None = None, story: bool = False) -> None:
    """Dark surface, recessive grid, modern sans serif (FONTS first if given);
    larger type for a phone story."""
    sns.set_theme(
        context="talk" if story else "notebook",
        style="darkgrid",
        font="sans-serif",
        rc={
            "font.sans-serif": (fonts or []) + FONTS,
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": MUTED,
            "axes.titlecolor": INK,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.titlepad": 10 if story else 6,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": INK,
            "lines.linewidth": 2,
            "lines.solid_capstyle": "round",
            "legend.frameon": False,
            "legend.labelcolor": INK,
        },
    )


def panels(story: bool) -> tuple[Figure, tuple[Axes, Axes]]:
    """Two panels: side by side for a report, stacked for a phone story."""
    # 6.4 in tall leaves the panels their height above the footnotes
    shape, size = ((2, 1), STORY_INCHES) if story else ((1, 2), (12, 6.4))
    figure, axes = plt.subplots(*shape, figsize=size)
    return figure, (axes[0], axes[1])


def footer(figure: Figure, notes: Iterable[str], story: bool) -> float:
    """Draw NOTES at the bottom left; return their height as a figure fraction.
    A story's footer sits on the edge of its bottom zone."""
    size = 11 if story else 9
    text = "\n".join(
        textwrap.fill(note, 76 if story else 165, break_on_hyphens=False)
        for note in notes
    )
    if not text:
        return 0.0
    figure.text(
        STORY_SIDE if story else 0.01,
        STORY_BOTTOM if story else 0.01,
        text,
        va="bottom",
        fontsize=size,
        color=MUTED,
        linespacing=1.25,
    )
    return (text.count("\n") + 1) * size * 1.25 * 1.32 / 72 / figure.get_figheight()


def story_header(env: str) -> str:
    """About 68 characters of 14 pt text fit between the story's side margins:
    longer header rows break at their · separators, then at spaces."""
    return "\n".join(
        textwrap.fill(part, 68, break_on_hyphens=False)
        for row in env.split("\n")
        for part in (row.split("  ·  ") if len(row) > 68 else [row])
    )


def first_sentence(note: str) -> str:
    """A story keeps each footnote's first sentence; the report keeps it whole."""
    return re.split(r"(?<=\.)\s", note, maxsplit=1)[0]


def y_ticks(axes: Axes, story: bool) -> None:
    """Linear axes: about six round ticks on a story, none below zero (a negative
    bottom only makes room for labels). Log axes keep their decade ticks."""
    if axes.get_yscale() == "log":
        # every decade: a short story panel would otherwise skip some
        axes.yaxis.set_major_locator(LogLocator(numticks=12))
        axes.yaxis.set_minor_formatter(NullFormatter())
        return
    if story:
        axes.yaxis.set_major_locator(MaxNLocator(6, steps=[1, 2, 2.5, 5, 10]))
    low, high = axes.get_ylim()
    axes.set_yticks([t for t in axes.get_yticks() if max(low, 0) <= t <= high])


def story_layout(figure: Figure, title: str, env: str, note_height: float) -> None:
    """Title, header and key inside the story's safe zone, then the stacked panels."""
    # Heights as figure fractions: 24 pt title lines, 14 pt header lines at 1.2
    # spacing, then room for an 18 pt panel title and its pad.
    top, line_height = 1 - STORY_TOP, 14 * 1.2 * 1.32 / 72 / STORY_INCHES[1]
    figure.suptitle(
        title,
        x=STORY_SIDE,
        y=top,
        ha="left",
        va="top",
        fontsize=24,
        fontweight="semibold",
    )
    below = top - 0.036 * (title.count("\n") + 1)
    figure.text(
        STORY_SIDE, below, env, va="top", fontsize=14, color=MUTED, linespacing=1.2
    )
    below -= line_height * (env.count("\n") + 1)
    if figure.legends:
        figure.legends[0].set_bbox_to_anchor((STORY_SIDE, below - 0.008))
        below -= 0.03
    # extra x tick padding, a row kept free for labels under the panel
    tick = figure.axes[-1].xaxis.get_major_ticks()[0]
    pad = (tick.get_pad() - mpl.rcParams["xtick.major.pad"]) / 72 / STORY_INCHES[1]  # type: ignore[func-returns-value]
    # Stacked panels share the x axis: only the bottom one labels it.
    figure.axes[0].set_xlabel("")
    figure.axes[0].tick_params(labelbottom=False)
    for axes in figure.axes:
        # horizontal grid only, markers drawn over the zero line
        axes.grid(visible=False, axis="x")
        for mark in axes.lines:
            mark.set_clip_on(False)
    figure.subplots_adjust(
        left=STORY_SIDE + 0.1,
        right=1 - STORY_SIDE,
        top=below - 0.05,
        # x labels stay above the footer and the bottom zone
        bottom=STORY_BOTTOM + 0.065 + pad + note_height + (0.015 if note_height else 0),
        hspace=0.4,  # the lower panel's title clears labels under the upper panel
    )


def wide_layout(figure: Figure, title: str, env: str, note_height: float) -> None:
    """Title and header across the top, the key under them, panels side by side."""
    lines = env.count("\n") + 1
    figure.suptitle(
        title, x=0.01, y=0.99, ha="left", va="top", fontsize=15, fontweight="semibold"
    )
    figure.text(0.01, 0.93, env, va="top", fontsize=10, color=MUTED)
    top = 0.86 - 0.04 * lines
    if figure.legends:
        figure.legends[0].set_bbox_to_anchor((0.01, 0.92 - 0.03 * lines))
        top -= 0.05
    figure.tight_layout()
    # below the header text, above the footer
    figure.subplots_adjust(top=top, bottom=0.15 + note_height)


def box(label: Annotation) -> Any:
    """The label's text alone, without its leader, where it is drawn now."""
    renderer = label.figure.canvas.get_renderer()  # type: ignore[attr-defined]
    label.update_positions(renderer)
    return Text.get_window_extent(label, renderer)


def clear(label: Annotation) -> bool:
    """The label's text is 8 px from every other label in its panel."""
    mine = box(label).padded(8)
    others = (t for t in label.axes.texts if t is not label)  # type: ignore[union-attr]
    return not any(mine.overlaps(box(t)) for t in others if isinstance(t, Annotation))


def raised(label: Annotation) -> bool:
    """The label sits above its point."""
    return label.get_verticalalignment() == "bottom"


def untangle(axes: Axes) -> None:
    """After layout, move colliding labels: a note in panel fractions to the panel's
    foot, a label in the panel title below its point, one of two above (see part)."""
    texts = [t for t in axes.texts if isinstance(t, Annotation)]
    for note in texts:
        if note.anncoords == "axes fraction" and not clear(note):
            note.xyann = (note.xyann[0], 1 - note.xyann[1])
            note.set_verticalalignment("bottom")
    points = sorted(
        filter(lambda t: t.anncoords == "offset points", texts), key=lambda t: t.xy[0]
    )
    title = axes._left_title.get_window_extent()  # type: ignore[attr-defined]  # pylint: disable=protected-access
    for label in filter(raised, points):  # style's left title has no public getter
        if box(label).overlaps(title):  # a top label in the panel title
            label.xyann = (0, -12)
            label.set_verticalalignment("top")
    part(points)


def part(points: list[Annotation]) -> None:
    """Of two overlapping labels above their points, move one below its point (the
    one alone at its x, then the lower), else the lone one higher."""
    xs = [t.xy[0] for t in points]
    for pair in pairwise(list(filter(raised, points))):
        if clear(pair[0]) or clear(pair[1]):
            continue
        alone = list(filter(lambda t: xs.count(t.xy[0]) == 1, pair))
        lower = [*alone, min(pair, key=lambda t: t.xy[1])]
        for label, offset in [*product(lower, [(0, -12)]), *product(alone, [(0, 40)])]:
            old, label.xyann = label.xyann, offset
            label.set_verticalalignment("top" if offset[1] < 0 else "bottom")
            if clear(label):
                break
            label.xyann = old
            label.set_verticalalignment("bottom")


def finish(
    figure: Figure, title: str, env: str, path: Path, notes: Iterable[str] = ()
) -> None:
    """Title (a newline splits a run identifier from the comparison), environment lines
    under it, NOTES as a footer, then PNG for the report and SVG to edit. A story
    (told by canvas size) keeps text in the safe zone and each note's first sentence."""
    story = tuple(figure.get_size_inches()) == STORY_INCHES
    if story:
        notes = [first_sentence(note) for note in notes]
        env = story_header(env)
        # about 38 characters of 24 pt text fit between the side margins
        title = "\n".join(textwrap.fill(row, 38) for row in title.split("\n"))
    else:
        title = title.replace("\n", ": ")
    note_height = footer(figure, notes, story)
    sns.despine(fig=figure, left=True, bottom=True)
    for axes in figure.axes:
        y_ticks(axes, story)
        for label in axes.texts:  # the line passes behind its labels
            label.set_bbox({"boxstyle": "square,pad=0.1", "fc": SURFACE, "ec": "none"})
    (story_layout if story else wide_layout)(figure, title, env, note_height)
    for axes in figure.axes:
        untangle(axes)
    for suffix in (".png", ".svg"):
        figure.savefig(path.with_suffix(suffix), dpi=200)
    plt.close(figure)


def line(axes: Axes, data: pd.DataFrame, x: str, y: str, **kwargs: Any) -> None:
    """2 px line with 8 px end-ringed markers."""
    sns.lineplot(
        data=data,
        x=x,
        y=y,
        ax=axes,
        marker="o",
        markersize=8,
        markeredgecolor=SURFACE,
        markeredgewidth=2,
        **kwargs,
    )


def merged(
    ranked: pd.DataFrame, y: str, text: Callable[[float], str], hue: str | None
) -> list[tuple[str, float]]:
    """Label text and value per point, lowest first. Points that would print the
    same value share one label naming their series: one marker hides the other."""
    entries: list[tuple[str, float, list[str]]] = []
    for _, row in ranked.iterrows():
        shown = text(row[y]) + str(row.get("mark", ""))
        if hue and entries and entries[-1][0] == shown:
            entries[-1][2].append(str(row[hue]))
        else:
            entries.append((shown, row[y], [str(row[hue]) if hue else ""]))
    return [
        (f"{' and '.join(names)}: {shown}" if len(names) > 1 else shown, value)
        for shown, value, names in entries
    ]


def near(axes: Axes, a: float, b: float) -> bool:
    """Values within 6% of the panel's height, whose labels would touch."""
    low, high = axes.get_ylim()
    scale = math.log10 if axes.get_yscale() == "log" else float
    return abs(scale(a) - scale(b)) < 0.06 * abs(scale(high) - scale(low))


def place(axes: Axes, values: list[float], rank: int, last: bool) -> dict[str, Any]:
    """Offset, alignment and leader of the label of VALUES[RANK], values sorted:
    the highest above, the lowest below (further out, with a leader, when near the
    next value), any middle one beside (on the left at the LAST x, inside the
    panel). A lowest point near the panel's foot is labelled beside it too, on the
    side the middle label leaves free."""
    count, value = len(values), values[rank]
    to_axes = axes.transData + axes.transAxes.inverted()
    floor = rank == 0 < count - 1 and to_axes.transform((1, value))[1] < 0.12
    close = (
        count > 1
        and rank in (0, count - 1)
        and any(
            near(axes, value, other)
            for other in values[max(rank - 1, 0) : rank + 2]
            if other != value
        )
    )
    gap, leader = (13, LEADER) if close else (8, None)
    if rank == count - 1:
        return {
            "xytext": (0, gap),
            "ha": "center",
            "va": "bottom",
            "arrowprops": leader,
        }
    if rank == 0 and not floor:
        return {"xytext": (0, -gap), "ha": "center", "va": "top", "arrowprops": leader}
    side = ((-8, 0), "right") if last != (floor and count > 2) else ((8, 0), "left")
    return {"xytext": side[0], "ha": side[1], "va": "center"}


def labels(
    axes: Axes,
    data: pd.DataFrame,
    columns: tuple[str, str, str | None],
    text: Callable[[float], str],
) -> None:
    """A value at every point, in ink, with a "mark" column's text appended;
    COLUMNS are x, y and the series (hue) column. Set the y range first: labels of
    close values get a leader line, see place."""
    x, y, hue = columns
    last = data[x].max()
    for at, group in data.groupby(x):
        entries = merged(group.sort_values(y), y, text, hue)
        values = [value for _, value in entries]
        for rank, (shown, value) in enumerate(entries):
            axes.annotate(
                shown,
                (at, value),
                textcoords="offset points",
                fontsize="small",
                color=INK,
                **place(axes, values, rank, at == last),
            )


def key(figure: Figure, axes: Axes, names: list[str]) -> None:
    """One horizontal legend for both panels, from AXES' lines; the layout puts it
    under the header."""
    handles, _ = axes.get_legend_handles_labels()
    for panel in figure.axes:
        if (legend := panel.get_legend()) is not None:
            legend.remove()
    figure.legend(
        handles,
        names,
        ncol=len(names),
        loc="upper left",
        borderaxespad=0,
        borderpad=0,
        labelcolor=INK,
    )


def limit(
    axes: Axes, frame: pd.DataFrame, column: str, default: tuple[float, float] | None
) -> None:
    """Y range from --ylim (frame.attrs["ylim"]), shared by charts of separate
    runs, else DEFAULT, else matplotlib's."""
    fixed = frame.attrs.get("ylim", {}).get(column) or default
    if fixed:
        axes.set_ylim(*fixed)


def level_axis(axes: Axes, levels: list[int], story: bool) -> None:
    """Log-2 axis with a tick at each level. Levels under 1.3x apart turn every tick
    label upright; of a pair under 2x apart, the upper label starts at its tick."""
    close = [b < a * 1.3 for a, b in pairwise(levels)]
    axes.set_xscale("log", base=2)
    axes.set_xticks(levels, [str(v) for v in levels], rotation=90 if any(close) else 0)
    ticks = axes.get_xticklabels()
    if not any(close):
        for (a, b), right in zip(pairwise(levels), ticks[1:], strict=True):
            if b < a * 2:
                right.set_horizontalalignment("left")
    if story:
        axes.margins(x=0.08)  # a left-aligned last tick stays out of the side zone


def separate(axes: Axes, levels: list[int], values: list[float]) -> None:
    """One series: of two levels under 2x apart, label the lower point below it."""
    for index, (a, b) in enumerate(pairwise(levels), 1):
        if b < a * 2:
            lower = index if values[index] < values[index - 1] else index - 1
            axes.texts[lower].set_position((0, -12))
            axes.texts[lower].set_verticalalignment("top")


def show_cap(
    axes: Axes, short: pd.DataFrame, caps: dict[str, int | None], colors: dict[str, str]
) -> None:
    """Point a note from the decode panel's top right, empty because decode slows
    as clients grow, at each capped run's highest level: how many clients it had
    and how many the server ran. See untangle."""
    for row, (run, cap) in enumerate(caps.items()):
        over = short[(short.run == run) & (short.concurrency > (cap or math.inf))]
        if over.empty:
            continue
        last = over.iloc[-1]
        axes.annotate(
            f"{last.concurrency} clients, up to {cap} running",
            (last.concurrency, last.decode_tps),
            xytext=(0.98, 0.97 - 0.1 * row),
            textcoords="axes fraction",
            ha="right",
            va="top",
            fontsize="small",
            color=colors[run],
            arrowprops=LEADER,
        )


def concurrency_chart(
    frame: pd.DataFrame, path: Path, title: str, env: str, story: bool = False
) -> None:
    """Total and per-request speed in two panels: two axes, never one twin. One line
    per "run"; each run's levels above its frame.attrs["running_cap"] get a "*"."""
    short = frame[frame.stage == "short"].sort_values("concurrency")
    short = short.assign(run=short.get("run", ""))
    caps: dict[str, int | None] = frame.attrs.get("running_cap") or {}
    short["mark"] = [
        "*" if level > (caps.get(run) or math.inf) else ""
        for run, level in zip(short.run, short.concurrency, strict=True)
    ]
    colors = dict(zip(dict.fromkeys(short.run), SERIES, strict=False))
    levels = sorted(short.concurrency.unique())
    figure, pair = panels(story)
    for axes, column, heading in zip(
        pair,
        ("output_tps", "decode_tps"),
        ("Total output (tokens/s)", "Per-request decode = 1 ÷ TPOT p50 (tok/s)"),
        strict=True,
    ):
        line(
            axes,
            short,
            "concurrency",
            column,
            hue="run",
            palette=colors,
            legend="auto" if len(colors) > 1 else False,
        )
        level_axis(axes, levels, story)
        axes.set(title=heading, xlabel=CLIENTS, ylabel="")
        # headroom for the top label
        limit(axes, frame, column, (0, short[column].max() * (1.2 if story else 1.12)))
        axes.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        labels(axes, short, ("concurrency", column, "run"), lambda v: f"{v:,.0f}")
        if len(colors) == 1:
            separate(axes, levels, list(short[column]))
    show_cap(pair[1], short, caps, colors)
    if len(colors) > 1:
        key(figure, pair[0], list(colors))
    notes = [TOTAL_NOTE, DECODE_NOTE] + ([] if story else [SUM_NOTE])
    finish(figure, title, env, path, notes + cap_notes(short, caps))


def tokens(count: float) -> str:
    """4K, 131K, 1M."""
    return f"{count / 1e6:g}M" if count >= 1e6 else f"{count / 1000:,.0f}K"


def seconds(value: float) -> str:
    """0.4, 8.3, 21, 625."""
    return f"{value:.1f}" if value < 10 else f"{value:,.0f}"


def context_chart(
    frame: pd.DataFrame, path: Path, title: str, env: str, story: bool = False
) -> None:
    """Time to first token and decode speed against prompt length, per client count.
    A client count missing at a prompt length says "no result" in its color."""
    context = frame[frame.stage != "short"].sort_values("prompt_tokens")
    figure, pair = panels(story)
    levels = sorted(context.concurrency.unique())
    ticks = sorted(context.prompt_tokens.round(-3).unique())
    for axes, column, heading in (
        (pair[0], "ttft_p50", "Time to first token, median (s, log scale)"),
        (pair[1], "decode_tps", "Per-request decode = 1 ÷ TPOT p50 (tok/s)"),
    ):
        line(
            axes,
            context,
            "prompt_tokens",
            column,
            hue="concurrency",
            palette=dict(zip(levels, SERIES, strict=False)),
            hue_order=levels,
        )
        axes.set_xscale("log", base=2)
        axes.set_xticks(ticks, [tokens(t) for t in ticks])
        axes.minorticks_off()
        axes.set(title=heading, xlabel="Prompt length (tokens, log scale)", ylabel="")
        axes.tick_params(axis="x", pad=22 if story else 14)  # room for labels under 0
    pair[0].set_yscale("log")
    pair[0].yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    pair[0].margins(y=0.15 if story else 0.12)
    limit(pair[0], frame, "ttft_p50", None)
    # room for labels above the top point and, under zero, below the lowest
    top = context.decode_tps.max() * (1.2 if story else 1.12)
    limit(pair[1], frame, "decode_tps", (-top * (0.12 if story else 0.08), top))
    labels(pair[0], context, ("prompt_tokens", "ttft_p50", "concurrency"), seconds)
    labels(
        pair[1],
        context,
        ("prompt_tokens", "decode_tps", "concurrency"),
        lambda v: f"{v:.0f}",
    )
    key(figure, pair[0], [f"{v} client{'' if v == 1 else 's'}" for v in levels])
    notes = no_result(figure, context, levels, frame.attrs.get("batch_tokens"))
    finish(figure, title, env, path, [TTFT_NOTE, DECODE_NOTE] + notes)


def gap_label(axes: Axes, text: str, at: float, values: list[float], **kw: Any) -> None:
    """TEXT at x AT, at the panel's top or foot, whichever is further from VALUES,
    the points already drawn at that x."""
    to_axes = axes.transData + axes.transAxes.inverted()
    heights = [to_axes.transform((at, value))[1] for value in values]
    foot = min(heights) > 1 - max(heights)
    axes.annotate(
        text,
        (at, 0.03 if foot else 0.97),
        xycoords=("data", "axes fraction"),
        va="bottom" if foot else "top",
        fontsize="small",
        **kw,
    )


def no_result(
    figure: Figure, context: pd.DataFrame, levels: list[int], batch_tokens: Any
) -> list[str]:
    """Write "N: no result" in both panels where a prompt length lacks client
    count N; return a footnote per gap, with the reason when the manifest's
    --context-max-batch-tokens (BATCH_TOKENS) explains it."""
    notes = []
    last = context.prompt_tokens.max()
    for stage, group in context.groupby("stage"):
        at = group.prompt_tokens.max()
        for color, level in zip(SERIES, levels, strict=False):
            if level in set(group.concurrency):
                continue
            for axes, column in zip(
                figure.axes, ("ttft_p50", "decode_tps"), strict=True
            ):
                gap_label(
                    axes,
                    f"{level}: no result",
                    at,
                    list(group[column]),
                    ha="right" if at == last else "center",
                    color=color,
                )
            target = re.fullmatch(r"ctx-(\d+)", str(stage))
            where = f"No result for {level} clients at {tokens(at)}"
            if target and batch_tokens and int(target[1]) * level > int(batch_tokens):
                notes.append(
                    f"{where}: this run skipped batches over {int(batch_tokens):,} "
                    "prompt tokens (--context-max-batch-tokens)."
                )
            else:
                notes.append(f"{where} in this run folder.")
    return notes


def subtitle(frame: pd.DataFrame, stage: str, cap: int) -> str:
    """What each request was: prompt size (short sweep) and the output cap."""
    output = f"{cap:,}-token output cap per request"
    if stage == "short":
        prompt = frame[frame.stage == "short"].prompt_tokens.mean()
        return f"Mean prompt {prompt:,.0f} tokens · {output}"
    return output


def environment(
    manifest: dict[str, Any], extra: str | None, utc_offset_hours: int = 0
) -> str:
    """EXTRA, then provenance: model, server build and start time from the manifest."""
    zone = timezone(timedelta(hours=utc_offset_hours))
    started = datetime.fromtimestamp(manifest["started_unix"], zone)
    try:
        metadata = json.loads(manifest["server_version"])
    except (ValueError, TypeError):
        metadata = {}
    if not isinstance(metadata, dict):
        metadata = {}
    version = metadata.get("version")
    server = metadata.get("server", "vLLM")
    runtime = f"  ·  {server} {version}" if version else ""
    text = (
        f"Model {manifest['model']}{runtime}"
        f"  ·  run started {started:%Y-%m-%d %H:%M} {started.tzname()}"
    )
    return (extra + "\n" if extra else "") + text


def common(lines: list[str]) -> str:
    """The "  ·  " parts that every line shares, in the first line's order."""
    parts = [text.split("  ·  ") for text in lines]
    return "  ·  ".join(p for p in parts[0] if all(p in other for other in parts[1:]))


def header(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> tuple[str, dict[str, Any]]:
    """Chart environment text, per-stage generation caps and the context batch
    limit, from the folders' manifest.json files or, without them, from the flags.
    Several folders: the provenance keeps what they share; their caps must agree."""
    paths = [folder / "manifest.json" for folder in args.inputs]
    manifests = [json.loads(p.read_text("utf-8")) for p in paths if p.exists()]
    if not manifests and not args.environment:
        parser.error(f"{paths[0]} is missing: pass --environment with the model")
    provenance = [environment(m, None, args.utc_offset_hours) for m in manifests]
    env = "\n".join(filter(None, [args.environment, common(provenance or [""])]))
    caps: dict[str, Any] = {}
    for stage, field in (
        ("short", "short_max_output"),
        ("context", "context_max_output"),
        ("batch_tokens", "context_max_batch_tokens"),
    ):
        found = {m["arguments"].get(field) for m in manifests} or {None}
        if len(found) > 1:
            parser.error(f"the input folders' manifests differ in {field}")
        caps[stage] = getattr(args, field, None) or found.pop()
    return env, caps


def y_range(text: str) -> tuple[str, tuple[float, float]]:
    """--ylim COLUMN=LOW,HIGH."""
    column, _, bounds = text.partition("=")
    low, high = (float(value) for value in bounds.split(","))
    if column not in YLIM_COLUMNS or not low < high:
        raise ValueError(text)
    return column, (low, high)


def arguments(argv: list[str] | None) -> tuple[argparse.ArgumentParser, Any]:
    """The command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+", help="bench_matrix folders")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--utc-offset-hours", type=int, default=0)
    parser.add_argument(
        "--environment",
        help="hardware and server settings for the chart header, which the "
        "manifest does not record, e.g. '8x MetaX C550, TP8, BF16 KV'",
    )
    parser.add_argument(
        "--name",
        help="short identifier that leads each chart title, "
        "e.g. 'DeepSeek C550 with DSpark'",
    )
    parser.add_argument(
        "--series",
        action="append",
        metavar="LABEL",
        help="one per input folder, in order: each folder becomes a line labelled "
        "LABEL, with its own running cap, on one concurrency chart (no context chart)",
    )
    parser.add_argument(
        "--ylim",
        action="append",
        type=y_range,
        default=[],
        metavar="COLUMN=LOW,HIGH",
        help="fixed y range for one of " + ", ".join(YLIM_COLUMNS) + ", so that "
        "charts of runs plotted separately share their scales; repeatable",
    )
    for stage in ("short", "context"):
        parser.add_argument(
            f"--{stage}-max-output",
            type=int,
            help=f"generation cap of the {stage} stage, for folders without "
            "manifest.json (glm-bench.sh, sweep.sh); overrides the manifest",
        )
    parser.add_argument(
        "--layout",
        choices=("wide", "story"),
        default="wide",
        help="wide: panels side by side; story: stacked on a 1440 x 2560 "
        "Instagram Story canvas with text inside its safe zone",
    )
    parser.add_argument(
        "--font-dir",
        type=Path,
        help="folder of .otf/.ttf files to use first, searched recursively; "
        "the default is .cache/fonts, which holds Source Sans 3",
    )
    args = parser.parse_args(argv)
    if args.series and len(args.series) != len(args.inputs):
        parser.error("give one --series label per input folder")
    return parser, args


def main(argv: list[str] | None = None) -> None:
    """Write tables.md and the two charts."""
    parser, args = arguments(argv)
    frame = load(args.inputs, args.series)
    env, caps = header(parser, args)
    runs = zip(args.series or [""], args.inputs, strict=False)
    frame.attrs |= {
        "running_cap": {run: running_cap(folder) for run, folder in runs},
        "batch_tokens": caps["batch_tokens"],
        "ylim": dict(args.ylim),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "tables.md").write_text(tables(frame), encoding="utf-8")
    story = args.layout == "story"
    style(register_fonts(args.font_dir), story)
    charts = {
        "short": (concurrency_chart, "Output speed vs. concurrent clients"),
        "context": (context_chart, "Latency and speed vs. prompt length"),
    }
    for stage, (chart, title) in charts.items():
        rows = frame[(frame.stage == "short") == (stage == "short")]
        if rows.empty or (stage == "context" and args.series):
            continue  # --series overlays the concurrency chart only
        name = chart.__name__.removesuffix("_chart")
        if caps[stage] is None:
            parser.error(f"pass --{stage}-max-output: no manifest gives it")
        lines = subtitle(frame, stage, int(caps[stage])) + "\n" + env
        title = f"{args.name}\n{title}" if args.name else title
        chart(frame, args.output / name, title, lines, story)


if __name__ == "__main__":
    main()
