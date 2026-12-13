At 360 px phone width, each Story plot is about **281 px wide and 62 px tall**. That is the main failure. The wide version gives the same measurements enough height to show both the shape of each curve and its scale. In the Story, the first four throughput points sit within about 4 phone pixels of one another, and the reader has to reconstruct the trend from the numbers above them.

## Ranked problems

1. **Too little of the safe area goes to data.** The chosen top and bottom reserves leave 51% of the canvas, or 1,306 source pixels. The two plotting rectangles together use only about 494 of those pixels. I’d keep the agreed safe zones for the default export and change the subplot bounds to `top=.705, bottom=.412, left=.155, right=.94, hspace=.26`. That gives each panel **332 source pixels, or 83 phone pixels**, a 34% increase. It also gives the bottom x-axis caption more clearance. Its current text extends roughly 30 source pixels into the chosen bottom reserve.

   For an organic-only export, I’d question spending **896 source pixels** on the bottom reserve. The supplied reference is an ads placement guide. It redirected to login when checked, so I can’t independently verify the percentages or establish an organic Story requirement from it. A second layout worth previewing in the actual Story viewer uses an **experimental 15% bottom reserve** and `bottom=.212`, keeping the same top and side reserves. Each panel becomes **558 source pixels, or 140 phone pixels**. Treat 15% as a design trial and check the lowest caption against the viewer controls before adopting it. [Meta Ads Guide for Instagram Stories](https://www.facebook.com/business/ads-guide/update/image/instagram-story)

2. **The y-axes give too few reference values.** Throughput shows `0` and `2,000`, while the highest point is `3,021`. Decode speed shows `0` and `50`, leaving the reader without a single interior reference for the fall from `46` to `15`. The existing `max() * 1.12` limits leave tick selection to Matplotlib on exceptionally short axes. For this data, use **0–3,600 with ticks at 0, 1,000, 2,000, 3,000**, and **0–55 with ticks at 0, 10, 20, 30, 40, 50**. Both panels retain a meaningful zero and enough space above the peak for its label. On the throughput axis, use `1k`, `2k`, `3k` to save gutter width and keep the exact comma-formatted values on the points.

3. **The header takes four widely spaced lines while its text is still small on a phone.** At 200 dpi and 360 px display width, 1 Matplotlib point becomes about 0.69 display pixels. The current 24 pt title is about 17 px, but the 13 pt environment text is only 9 px, with baselines about 16 px apart. Keep the title at **24 pt semibold**. Use **16 pt** for the environment, `linespacing=1.04`, and move it to `y=.826`. Put model and hardware first, then runtime, then workload. Shortening the phrases makes the larger type possible while preserving the benchmark conditions. Use **18 pt semibold** panel titles, **16 pt** ticks and point labels, and a **17 pt** x-axis caption. That puts the working numbers at roughly 11 px on a 360 px phone.

4. **The gap between panels buys less than its size suggests.** `hspace=.6` leaves about **148 source pixels** between plotting rectangles, or 60% of one plot’s height. Much of that space serves the second title because `axes.titlepad` is also **22 pt**. With the default bounds above, `hspace=.26` gives an **86 px** gap. Set each title’s `pad=6` pt and keep the concurrency ticks and caption on the bottom panel only. The shared category alignment is one of the Story layout’s strengths.

5. **The label problem is clearance, especially at the baseline.** There is no obvious point-label-to-point-label overlap in the supplied Story. The visible defect is that the upper panel clips the bottoms of its earliest markers. The uniform 8 pt upward label offset also puts `3,021` above the plotting rectangle, while `46` in the lower panel competes with its heading. Use **5 pt markers**, a **1 pt background-colored edge**, and **4 pt upward offsets**. Allow the marker at a low positive value to draw across the baseline. Keep centered labels with **0.48 category slots of end padding** so `3,021` clears the right safe margin. Keep all nine values on both panels.

6. **The palette works better than the grid.** The blue is easy to follow, the white values read clearly, and the muted text remains distinct on the dark surface. A second series color would add little because the panel headings already identify the metrics. The nine vertical gridlines compete with the sparse horizontal scale. Keep `SURFACE`, `INK`, `MUTED` and `SERIES[0]`. Turn off the x-grid and draw only horizontal major gridlines at **`#393936`, 0.65 pt**. The aligned markers and bottom ticks already identify the concurrency categories.

## Concrete patch sketch

These settings target the supplied concurrency Story and its four-line header. Keep `panels()` at `(7.2, 12.8)` inches and the export at 200 dpi. Apply the layout override specifically to the concurrency Story since `finish()` also serves the context chart.

**In `concurrency_chart()`**, use integer category slots in the Story branch. The current base-2 log axis happens to give identical spacing for this powers-of-two sweep. Explicit slots preserve the intended spacing if a later sweep omits a level. The limits below are tuned to the supplied benchmark.

```python
from matplotlib.ticker import FixedLocator, FuncFormatter

levels = sorted(short.concurrency.unique())
slots = {level: i for i, level in enumerate(levels)}
data = short.assign(slot=short.concurrency.map(slots))

specs = (
    ("output_tps", "Total output (tokens/s)", 3600, [0, 1000, 2000, 3000]),
    ("decode_tps", "Decode speed per request (tokens/s)", 55, list(range(0, 51, 10))),
)

for ax, (column, heading, ceiling, ticks) in zip(pair, specs, strict=True):
    line(ax, data, "slot", column, color=SERIES[0])
    plt.setp(
        ax.lines[0], linewidth=1.8, markersize=5,
        markeredgewidth=1, markeredgecolor=SURFACE, clip_on=False,
    )
    ax.set_xticks(range(len(levels)), labels=[str(v) for v in levels])
    ax.set_xlim(-0.48, len(levels) - 1 + 0.48)
    ax.set_ylim(0, ceiling)
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    if column == "output_tps":
        ax.yaxis.set_major_formatter(
            FuncFormatter(lambda v, _: f"{v / 1000:g}k" if v else "0")
        )

    ax.set_title(heading, loc="left", fontsize=18, fontweight="semibold", pad=6)
    ax.set(xlabel="", ylabel="")
    ax.tick_params(axis="both", labelsize=16, length=0, pad=4)
    ax.grid(False, axis="x")
    ax.grid(True, axis="y", which="major", color="#393936", linewidth=0.65)
    ax.set_axisbelow(True)

    for x, value in zip(data.slot, data[column], strict=True):
        ax.annotate(
            f"{value:,.0f}", (x, value), xytext=(0, 4),
            textcoords="offset points", ha="center", va="bottom",
            fontsize=16, color=INK,
        )

pair[0].tick_params(axis="x", labelbottom=False)
pair[1].set_xlabel("Concurrent requests", fontsize=17, labelpad=5)
```

This Story loop replaces the existing `labels()` call and close-level adjustment for this chart. Applying both would duplicate annotations. In `style()`, put `"Source Sans 3"` first in the Story font list and keep using `--font-dir` to register the family when needed.

**In the concurrency Story path through `finish()`**, replace the line-count height estimate with the following bounds. Compose the four header lines from the run metadata when available. The text here shows the intended wrapping for this image.

```python
env = (
    "GLM-5.3-Flash · W8A8 INT8 · 8× PPU-ZW810 96 GB · TP8\n"
    "SGLang 0.5.17 · BF16 KV cache · max reasoning effort\n"
    "16 real user queries · mean prompt 76 tokens\n"
    "4,096-token output cap per request · warm server · 22 Nov 2026"
)

figure.suptitle(
    title, x=.06, y=.86, ha="left", va="top",
    fontsize=24, fontweight="semibold", color=INK,
)
figure.text(
    .06, .826, env, ha="left", va="top",
    fontsize=16, linespacing=1.04, color=MUTED,
)
figure.subplots_adjust(
    left=.155, right=.94, top=.705, bottom=.412, hspace=.26,
)
```

The panel heights above are calculated from the subplot bounds. The proposed typography and label clearances are a patch sketch, not a verified render. For the read-only review, the most informative acceptance check would be the exported image at **360 × 640**, especially the last header line, the `3,021` label, and the bottom edge of “Concurrent requests.”