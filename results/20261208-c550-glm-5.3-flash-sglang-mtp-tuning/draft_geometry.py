"""Decompose the cost of one speculative decode step, from this run's sweeps.

Answers the question the main report leaves open: why 3 draft steps wins at one
client and loses at eight. Fits

    step(S) = F + O + S*d + (S + 1)*v

to the measured sweeps, where step(S) is a whole decode step at S draft steps,
F the unspeculated forward, O the one-off cost of entering the speculative path,
d one sequential draft pass and v one extra token in the target's verify batch.
A step commits `accept` tokens, so step(S) = TPOT(S) * accept(S).

With `--speculative-eagle-topk 1` the engine pins num_draft_tokens to
num_steps + 1, so S and the verify width move together and the fit gives d + v
but not the split. d is therefore estimated from the architecture and v follows.

Usage: python draft_geometry.py <this evidence folder>
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Each run folder's name, by the number of draft steps its server was started with.
RUNS = {0: "bench-specoff", 1: "bench-fixed1", 2: "bench-nextn2", 3: "bench-fixed3"}
# Measured at one client only, so it validates the fit instead of feeding it.
HELD_OUT = (5, "bench-fixed5")
# The draft is one transformer layer plus the lm_head, against 45 layers plus the
# same lm_head: about 9% of a target pass by active bytes read. The band covers an
# estimate wrong by a third either way.
DRAFT_SHARE = 0.09
DRAFT_BAND = (0.06, 0.12)
# Levels whose decode CUDA graph is larger than the batch they fill, which inflates
# their fitted cost per verify token.
PADDED = {12: 16, 24: 31}


def verify_calls(path: Path) -> float:
    """Sum of sglang:spec_verify_calls_total over the ranks in one snapshot."""
    total = 0.0
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("sglang:spec_verify_calls_total{"):
            total += float(line.rsplit(" ", 1)[1])
    return total


def read_run(folder: Path) -> dict[int, dict[str, float]]:
    """TPOT and accept length per concurrency level of one bench_matrix folder.

    Accept length is the case average: generated tokens over the change in
    spec_verify_calls_total, not the last-batch spec_accept_length gauge.
    """
    out: dict[int, dict[str, float]] = {}
    for path in (folder / "run" / "short").glob("c*-summary.json"):
        level = int(re.findall(r"c(\d+)-", path.name)[0])
        summary = json.loads(path.read_text(encoding="utf-8"))
        before = verify_calls(Path(str(path).replace("-summary.json", "-before.prom")))
        after = verify_calls(Path(str(path).replace("-summary.json", "-after.prom")))
        tokens = summary["completion_tokens_including_reasoning"]
        out[level] = {
            "tpot": summary["estimated_tpot_p50_seconds"] * 1000,
            "accept": tokens / (after - before) if after > before else 1.0,
            "output_tps": summary["output_tokens_per_second"],
        }
    return out


def fit(step: dict[int, float]) -> dict[str, float]:
    """F, O and d + v from the step costs at 0, 1, 2 and 3 draft steps.

    Steps 2 and 3 give the slope; step 1 minus step 0 carries the slope plus the
    one-off cost of entering the speculative path, which separates O.
    """
    marginal = ((step[2] - step[1]) + (step[3] - step[2])) / 2
    draft = DRAFT_SHARE * step[0]
    return {
        "F": step[0],
        "O": (step[1] - step[0]) - marginal,
        "m": marginal,
        "d": draft,
        "v": marginal - draft,
    }


def chain_acceptance(accept: dict[int, float]) -> list[float]:
    """Per-position acceptance of the draft chain, from accept lengths at 1 to 3.

    accept(S) = 1 + p1 + p1 p2 + p1 p2 p3, so each cumulative product is one
    subtraction away and each conditional probability one division.
    """
    cumulative = [accept[steps] - 1 for steps in (1, 2, 3)]
    products = [
        cumulative[0],
        cumulative[1] - cumulative[0],
        cumulative[2] - cumulative[1],
    ]
    out, previous = [], 1.0
    for product in products:
        out.append(product / previous)
        previous = product
    return out


def tree_accept(chain: list[float], steps: int, lift: float) -> float:
    """Accept length when every position's acceptance rises by the factor LIFT."""
    total, product = 1.0, 1.0
    for position in range(steps):
        product *= min(1.0, lift * chain[position])
        total += product
    return total


def required_lift(chain: list[float], steps: int, target: float) -> float | None:
    """Smallest acceptance lift reaching TARGET accept length, or None if the
    ceiling of steps + 1 puts it out of reach."""
    if tree_accept(chain, steps, 1.0) >= target:
        return 1.0
    ceiling = 1.0 / max(chain[:steps])
    if tree_accept(chain, steps, ceiling) < target:
        return None
    low, high = 1.0, ceiling
    for _ in range(60):
        middle = (low + high) / 2
        low, high = (
            (low, middle)
            if tree_accept(chain, steps, middle) >= target
            else (middle, high)
        )
    return high


def table(title: str, header: str, rows: list[str]) -> None:
    """One titled block of fixed-width rows."""
    print("\n" + title + "\n")
    print(header)
    for row in rows:
        print(row)


@dataclass(frozen=True)
class Sweeps:
    """Every sweep of this run, with the step costs and fits derived from them."""

    data: dict[int, dict[int, dict[str, float]]]
    levels: list[int]
    step: dict[int, dict[int, float]]
    fits: dict[int, dict[str, float]]
    chains: dict[int, list[float]]

    @classmethod
    def load(cls, evidence: Path) -> Sweeps:
        """Read the fixed-geometry runs and derive everything the tables need."""
        data = {steps: read_run(evidence / name) for steps, name in RUNS.items()}
        levels = sorted(set.intersection(*(set(run) for run in data.values())))
        step = {
            level: {
                steps: data[steps][level]["tpot"] * data[steps][level]["accept"]
                for steps in RUNS
            }
            for level in levels
        }
        return cls(
            data=data,
            levels=levels,
            step=step,
            fits={level: fit(step[level]) for level in levels},
            chains={
                level: chain_acceptance(
                    {s: data[s][level]["accept"] for s in (1, 2, 3)}
                )
                for level in levels
            },
        )


def report_fit(sweeps: Sweeps) -> None:
    """The fitted cost of a decode step and the pieces it splits into."""
    table(
        "Cost of one decode step, in ms, and the pieces it splits into",
        f"{'clients':>7}{'F no spec':>11}{'O spec':>8}{'d + v':>8}"
        f"{'d draft':>9}{'v token':>9}",
        [
            f"{level:>7}{f['F']:>11.2f}{f['O']:>8.2f}"
            f"{f['m']:>8.2f}{f['d']:>9.2f}{f['v']:>9.2f}"
            for level, f in sweeps.fits.items()
        ],
    )


def report_boundness(sweeps: Sweeps) -> None:
    """How much of the full compute-bound price an extra verify token pays.

    An extra token per request adds a 1/D share of the verify pass's tokens, so a
    pass whose time scaled with token count would charge that share of it.
    """
    rows = []
    for level, f in sweeps.fits.items():
        full_price = (sweeps.step[level][2] - f["O"] - 2 * f["d"]) / 3
        note = f"runs the {PADDED[level]} graph" if level in PADDED else ""
        rows.append(
            f"{level:>7}{level * 3:>8}{f['v']:>11.2f}{full_price:>12.2f}"
            f"{f['v'] / full_price * 100:>8.0f}%  {note}"
        )
    table(
        "How much of the full compute-bound price an extra verify token pays",
        f"{'clients':>7}{'tokens':>8}{'v charged':>11}"
        f"{'if compute':>12}{'bound':>8}  note",
        rows,
    )


def report_acceptance(sweeps: Sweeps) -> None:
    """Per-position acceptance of the draft chain, by concurrency."""
    table(
        "Per-position acceptance of the draft chain",
        f"{'clients':>7}{'p1':>8}{'p2':>8}{'p3':>8}",
        [
            f"{level:>7}" + "".join(f"{p:>8.3f}" for p in sweeps.chains[level])
            for level in sweeps.levels
        ],
    )


def report_tree(sweeps: Sweeps, label: str, widen: float) -> None:
    """What a width-2 tree at depth 2 would have to deliver to break even.

    The tree keeps the same sequential draft passes and only widens them, so it
    pays the extra verify tokens plus the widening. WIDEN is 0 while the draft
    pass is bandwidth bound and 1 once it is compute bound, which brackets it.
    """
    rows = []
    for level, f in sweeps.fits.items():
        extra = 2 * f["v"] + 2 * f["d"] * widen
        needed = (sweeps.step[level][2] + extra) / sweeps.data[2][level]["tpot"]
        lift = required_lift(sweeps.chains[level], 2, needed)
        if needed > 3.0:
            verdict = "impossible: over the 3.000 ceiling"
        elif lift is None:
            verdict = "needs near-perfect drafting"
        else:
            verdict = "plausible" if lift <= 1.15 else "needs a big lift"
        rows.append(
            f"{level:>7}{sweeps.data[2][level]['accept']:>8.3f}{needed:>8.3f}"
            f"{(f'{lift:.3f}' if lift else '-'):>8}  {verdict}"
        )
    table(
        f"Width-2 tree at depth 2, pruned to 5 verified tokens ({label})",
        f"{'clients':>7}{'now':>8}{'needed':>8}{'lift':>8}  verdict",
        rows,
    )


def report_sensitivity(sweeps: Sweeps) -> None:
    """How the one-client tree verdict moves with the estimated draft-pass share."""
    rows = []
    for share in (DRAFT_BAND[0], DRAFT_SHARE, DRAFT_BAND[1]):
        token = sweeps.fits[1]["m"] - share * sweeps.fits[1]["F"]
        needed = (sweeps.step[1][2] + 2 * token) / sweeps.data[2][1]["tpot"]
        lift = required_lift(sweeps.chains[1], 2, needed)
        rows.append(
            f"{share * 100:>11.0f}%{token:>9.2f}{needed:>8.3f}"
            f"{(f'{lift:.3f}' if lift else '-'):>8}"
        )
    table(
        "Sensitivity at one client to the estimated draft-pass share",
        f"{'draft share':>12}{'v token':>9}{'needed':>8}{'lift':>8}",
        rows,
    )


def report_held_out(sweeps: Sweeps, evidence: Path) -> None:
    """Predict the held-out run from the fit, and show the error."""
    steps, name = HELD_OUT
    held: dict[int, dict[str, Any]] = read_run(evidence / name)
    rows = []
    for level in sorted(set(held) & set(sweeps.levels)):
        f = sweeps.fits[level]
        predicted = f["F"] + f["O"] + steps * f["d"] + (steps + 1) * f["v"]
        measured = held[level]["tpot"] * held[level]["accept"]
        rows.append(
            f"{level:>7}{predicted:>11.2f}{measured:>10.2f}"
            f"{(measured - predicted) / measured * 100:>8.1f}%"
        )
    table(
        f"Held-out check: {steps} draft steps, not used in the fit",
        f"{'clients':>7}{'predicted':>11}{'measured':>10}{'error':>8}",
        rows,
    )


def main() -> None:
    """Print the fit, how compute bound each level is, and the tree break-even."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path, help="this evidence folder")
    args = parser.parse_args()
    sweeps = Sweeps.load(args.evidence)
    report_fit(sweeps)
    report_boundness(sweeps)
    report_acceptance(sweeps)
    report_tree(sweeps, "draft widening free", 0.0)
    report_tree(sweeps, "draft widening costs a full pass", 1.0)
    report_sensitivity(sweeps)
    report_held_out(sweeps, args.evidence)


if __name__ == "__main__":
    main()
