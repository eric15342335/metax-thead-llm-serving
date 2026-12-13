"""Results normalizer (phase 2 source of tools/results/index.py, plan rev. 4.2, s. 8).

Usage, from the repository root:
    python tools/results/index.py [--check]

Reads every results/*/run.yaml, validates it against tools/quality/run.schema.json
(required keys, enums, the series file rule), reads the data each series names, and
writes results/index.json, results/index.csv and results/README.md. These three, the
root status table and the site all come from this one normalized form. --check writes
nothing and exits 1 when a run.yaml is invalid or the three files differ from what it
would write (layout rule 4).

run.yaml uses a small YAML subset, so that this stays standard-library only: block
mappings indented by two spaces, scalars, quoted strings, and flow lists like [a, b].
Anything else is an error with the file and line.
"""

from __future__ import annotations

import csv
import io
import json
import re
import sys
from pathlib import Path
from typing import Any

Node = dict[str, Any]
# (indent, container, parent, key): parent[key] is container, so an empty mapping can
# become a list.
Frame = tuple[int, Any, Any, str]

ROOT = Path.cwd()
RESULTS = ROOT / "results"
SCHEMA = ROOT / "tools" / "quality" / "run.schema.json"
if not SCHEMA.exists():  # rehearsal: the schema sits beside this file
    SCHEMA = Path(__file__).with_name("run.schema.json")
CSV_COLUMNS = [
    "run",
    "date",
    "gpu",
    "cards",
    "model",
    "engine",
    "version",
    "kind",
    "status",
    "speculative",
    "title",
]
KEY_LINE = re.compile(r"([A-Za-z_][A-Za-z0-9_-]*):(.*)")
POINT_FIELDS = {
    "output_tok_s": "output_tokens_per_second",
    "input_tok_s": "input_tokens_per_second",
    "ttft_p50_s": "first_generated_text_p50_seconds",
    "ttft_p95_s": "first_generated_text_p95_seconds",
    "tpot_p50_s": "estimated_tpot_p50_seconds",
    "latency_p50_s": "request_latency_p50_seconds",
}


def scalar(text: str) -> object:
    """One YAML scalar or flow list."""
    text = text.strip()
    if text.startswith("[") and text.endswith("]"):
        return [scalar(x) for x in text[1:-1].split(",") if x.strip()]
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "'\"":
        return text[1:-1]
    if re.fullmatch(r"-?\d+", text):
        return int(text)
    if re.fullmatch(r"-?\d+\.\d+", text):
        return float(text)
    return {"true": True, "false": False, "null": None, "~": None}.get(text, text)


def content(raw: str) -> tuple[int, str] | None:
    """The indent and text of a line without its comment, or None for a blank line."""
    line = raw.split(" #", 1)[0].rstrip()
    if not line.strip() or line.lstrip().startswith("#"):
        return None
    return len(line) - len(line.lstrip(" ")), line.strip()


def close_blocks(stack: list[Frame], indent: int, item: bool) -> None:
    """Leave the blocks that a line at this indent ends."""
    while indent <= stack[-1][0] and not (
        item and isinstance(stack[-1][1], list) and indent == stack[-1][0]
    ):
        stack.pop()


def open_item(stack: list[Frame], indent: int, where: str) -> Node:
    """Start a "- key: value" list item; an empty mapping becomes the list holding
    it."""
    level, container, parent, pkey = stack[-1]
    if isinstance(container, dict) and not container and isinstance(parent, dict):
        container = parent[pkey] = []
        stack[-1] = (level, container, parent, pkey)
    if not isinstance(container, list):
        raise ValueError(f"{where}: a list item where a mapping was expected")
    entry: Node = {}
    container.append(entry)
    stack.append((indent, container, parent, pkey))
    stack.append((indent + 1, entry, container, ""))
    return entry


def parse(path: Path) -> Node:
    """The run.yaml subset described in the module docstring, plus block lists of
    mappings ("- label: x" items, as series needs)."""
    root: Node = {}
    stack: list[Frame] = [(-1, root, None, "")]
    for n, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = content(raw)
        if line is None:
            continue
        indent, body = line
        item = body.startswith("- ")
        if item:
            body = body[2:]
        m = KEY_LINE.fullmatch(body)
        if not m or indent % 2:
            raise ValueError(f"{path}:{n}: not in the run.yaml subset: {raw!r}")
        close_blocks(stack, indent, item)
        container = open_item(stack, indent, f"{path}:{n}") if item else stack[-1][1]
        key, value = m.group(1), m.group(2)
        if value.strip():
            container[key] = scalar(value)
        else:
            child: Node = {}
            container[key] = child
            stack.append((indent + (2 if item else 0), child, container, key))
    return root


def enum_problems(run: str, data: Node, props: Node) -> list[str]:
    """kind, status and the GPU name come from the schema's lists."""
    problems = []
    for key in ("kind", "status"):
        if key in data and data[key] not in props[key]["enum"]:
            problems.append(f"{run}: {key} {data[key]!r} not in {props[key]['enum']}")
    gpu = data.get("gpu", {})
    if (
        isinstance(gpu, dict)
        and gpu.get("name") not in props["gpu"]["properties"]["name"]["enum"]
    ):
        problems.append(f"{run}: unknown gpu {gpu.get('name')!r}")
    return problems


def series_problems(run: str, series: object) -> list[str]:
    """series is a list of bench_matrix mappings whose files stay in the run folder."""
    problems = []
    if not isinstance(series, list) or not all(isinstance(s, dict) for s in series):
        problems.append(f"{run}: series must be a list of mappings")
    for s in series if isinstance(series, list) else []:
        file = str(s.get("file", "")) if isinstance(s, dict) else ""
        if (
            file.startswith("/")
            or ".." in Path(file).parts
            or (isinstance(s, dict) and s.get("format") != "bench_matrix")
        ):
            label = s.get("label") if isinstance(s, dict) else s
            problems.append(
                f"{run}: series {label!r}: file must stay inside the run folder, "
                "format bench_matrix"
            )
    return problems


def validate(run: str, data: Node, schema: Node) -> list[str]:
    """Every way the run's run.yaml breaks the schema."""
    problems = [f"{run}: missing {k}" for k in schema["required"] if k not in data]
    props: Node = schema["properties"]
    problems += [f"{run}: unknown key {k}" for k in data if k not in props]
    problems += enum_problems(run, data, props)
    if not run.startswith(str(data.get("date", "")).replace("-", "")):
        problems.append(
            f"{run}: date {data.get('date')} does not match the folder name"
        )
    problems += series_problems(run, data.get("series", []))
    return problems


def level_key(kv: tuple[Any, Any]) -> int:
    """Concurrency levels sort as numbers; other names first."""
    return int(kv[0]) if str(kv[0]).isdigit() else 0


def points(folder: Path, series: Node) -> Node:
    """bench_matrix manifest.json -> short-prompt and long-context points, kept
    apart."""
    file = folder / str(series.get("file", ""))
    if ".." in Path(str(series.get("file", ""))).parts or not file.is_file():
        return {
            "short": [],
            "context": [],
            "error": f"no data file {series.get('file')}",
        }
    stages = json.loads(file.read_text(encoding="utf-8")).get("stages", {})
    out: Node = {"short": [], "context": []}
    for stage, levels in stages.items():
        kind = "short" if stage == "short" else "context"
        for level, v in sorted(levels.items(), key=level_key):
            point = {
                "stage": stage,
                "concurrency": int(level) if str(level).isdigit() else level,
            }
            point.update({name: v.get(field) for name, field in POINT_FIELDS.items()})
            out[kind].append(point)
    return out


def csv_text(runs: list[Node]) -> str:
    """index.csv: one row per run."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(CSV_COLUMNS)
    for r in runs:
        gpu, engine, spec = (
            r.get("gpu", {}),
            r.get("engine", {}),
            r.get("speculative", {}),
        )
        writer.writerow(
            [
                r["run"],
                r.get("date"),
                gpu.get("name"),
                gpu.get("cards"),
                r.get("model"),
                engine.get("name"),
                engine.get("version"),
                r.get("kind"),
                r.get("status"),
                spec.get("method", "none"),
                r.get("title"),
            ]
        )
    return buf.getvalue()


def readme_text(runs: list[Node]) -> str:
    """results/README.md: a table per GPU, newest run first."""
    lines = [
        "# Results",
        "",
        "Generated by `tools/results/index.py` from each run's `run.yaml`. "
        "Do not edit.",
        "",
    ]
    for gpu in sorted({r.get("gpu", {}).get("name", "?") for r in runs}):
        lines += [
            f"## {gpu}",
            "",
            "| Run | Model | Engine | Kind | Status |",
            "| --- | --- | --- | --- | --- |",
        ]
        for r in sorted(
            (r for r in runs if r.get("gpu", {}).get("name") == gpu),
            key=lambda r: str(r["run"]),
            reverse=True,
        ):
            engine = r.get("engine", {})
            lines.append(
                f"| [{r['run']}]({r['run']}/README.md) | {r.get('model')} "
                f"| {engine.get('name')} {engine.get('version')} "
                f"| {r.get('kind')} | {r.get('status')} |"
            )
        lines.append("")
    return "\n".join(lines)


def build() -> tuple[dict[str, str], list[str]]:
    """The three index files and the problems found on the way."""
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    runs: list[Node] = []
    problems: list[str] = []
    for yaml_path in sorted(RESULTS.glob("*/run.yaml")):
        run = yaml_path.parent.name
        try:
            data = parse(yaml_path)
        except ValueError as e:
            problems.append(str(e))
            continue
        problems += validate(run, data, schema)
        series = [
            {**s, **points(yaml_path.parent, s)}
            for s in data.get("series", [])
            if isinstance(s, dict)
        ]
        runs.append({"run": run, **data, "series": series})
    index_json = (
        json.dumps(
            {"schema": 1, "runs": runs}, indent=1, sort_keys=True, ensure_ascii=False
        )
        + "\n"
    )
    return {
        "index.json": index_json,
        "index.csv": csv_text(runs),
        "README.md": readme_text(runs),
    }, problems


def main() -> int:
    """Write the index, or with --check report what is stale or invalid."""
    outputs, problems = build()
    for p in problems:
        print("INVALID", p)
    if "--check" in sys.argv:
        stale = [
            name
            for name, text in outputs.items()
            if not (RESULTS / name).exists()
            or (RESULTS / name).read_text(encoding="utf-8") != text
        ]
        for name in stale:
            print(f"STALE results/{name}: run tools/results/index.py")
        return 1 if problems or stale else 0
    if problems:
        return 1
    for name, text in outputs.items():
        (RESULTS / name).write_text(text, encoding="utf-8", newline="\n")
    runs = len(json.loads(outputs["index.json"])["runs"])
    print(f"wrote results/index.json, index.csv and README.md for {runs} runs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
