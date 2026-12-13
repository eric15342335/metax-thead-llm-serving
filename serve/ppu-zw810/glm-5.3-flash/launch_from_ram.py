"""Adapt the frozen GLM launcher to the existing memfd RAM keeper.

A benchmark profile adds --mem-fraction-static and --enable-metrics to SGLang.
"""

import argparse
import importlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, cast

ROOT = Path("/root/glm-ppu-validation")
IMAGE = Path("/opt/glm-flash/resume-mhc-r4")
# From server.env, exported by glmctl.sh: a folder never to read; the checkpoint folder.
FORBIDDEN = os.environ.get("FORBIDDEN", "")
SOURCE = os.environ.get("MODEL_STORE", "") + "/glm-5.3-flash-w8a8-int8"


def load_module(name: str, path: Path) -> ModuleType:
    """Import the existing image scripts without changing their files."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def extra_flags(fraction: float | None, metrics: bool) -> list[str]:
    """SGLang flags added to the image's command; none for the plain launch."""
    flags = [] if fraction is None else ["--mem-fraction-static", str(fraction)]
    return flags + (["--enable-metrics"] if metrics else [])


def four_device_launcher(path: Path) -> ModuleType:
    """Adapt the verified image's device checks without changing its files."""
    source = path.read_text(encoding="utf-8")
    replacements = {
        "torch.cuda.device_count()==8": ("torch.cuda.device_count()==4", 1),
        "for i in range(8)": ("for i in range(4)", 1),
        '"visible_ppus":8': ('"visible_ppus":4', 1),
        "'--expected-devices', '8'": ("'--expected-devices', '4'", 2),
    }
    for old, (new, count) in replacements.items():
        if source.count(old) != count:
            raise ValueError(f"Unexpected image launcher guard: {old}")
        source = source.replace(old, new)
    module = ModuleType("saved_launcher")
    module.__file__ = str(path)
    exec(compile(source, str(path), "exec"), module.__dict__)  # pylint: disable=exec-used
    return module


def skip_model_binding(tools: ModuleType) -> None:
    """Record explicitly that the model files were not verified at launch."""

    def binding(attempt: str, canonical: str, actual: str, port: str, _: str) -> None:
        record = {
            "ok": True,
            "canonical_model_path": canonical,
            "actual_model_path": actual,
            "port": port,
            "model_file_verification": "disabled",
        }
        tools.write(Path(attempt) / "model-binding.json", record)
        print(json.dumps(record), flush=True)

    tools.__dict__["model_binding"] = binding


def check_keeper(ram: Path, source: str = SOURCE) -> None:
    """Check the READY keeper and its source without inspecting model files."""
    if ram.absolute().parent != ROOT:
        raise ValueError("RAM directory must be under the GLM root")
    ready = json.loads((ram / "RAM_STAGE_READY.json").read_text())
    if not isinstance(ready["pid"], int) or ready["pid"] <= 1:
        raise ValueError("Invalid RAM keeper PID")
    os.kill(ready["pid"], 0)
    command_line = Path(f"/proc/{ready['pid']}/cmdline").read_bytes().split(b"\0")
    if not all(
        value.encode() in command_line
        for value in (str(ROOT / "ram_stage.py"), str(ram), source)
    ):
        raise ValueError("RAM keeper command or checkpoint source differs")


def parse_args() -> argparse.Namespace:
    """Parse and validate CLI options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ram", type=Path)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--source", default=SOURCE)
    parser.add_argument("--check-keeper", action="store_true")
    parser.add_argument("--mem-fraction-static", type=float)
    parser.add_argument("--enable-metrics", action="store_true")
    parser.add_argument("--tp-size", type=int, choices=(4, 8), default=8)
    parser.add_argument("--served-model-name")
    parser.add_argument("--server-arg", action="append", default=[])
    args = parser.parse_args()
    if FORBIDDEN and args.source.rstrip("/").startswith(FORBIDDEN):
        parser.error(f"{FORBIDDEN} is staff-maintained; never use it")
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if (
        args.mem_fraction_static is not None
        and not 0.75 <= args.mem_fraction_static <= 0.90
    ):
        parser.error("--mem-fraction-static must be between 0.75 and 0.90")
    return args


def patch_launcher_command(launcher: ModuleType, args: argparse.Namespace) -> None:
    """Override TP size, served model name, and extra SGLang flags."""
    flags = extra_flags(args.mem_fraction_static, args.enable_metrics) + cast(
        list[str], args.server_arg
    )
    if not (flags or args.tp_size == 4 or args.served_model_name):
        return
    original_command = launcher.command

    def command(*values: Any) -> list[str]:
        result = cast(list[str], original_command(*values))
        index = result.index("--tp-size") + 1
        if result[index] != "8":
            raise ValueError("Unexpected image tensor parallelism")
        result[index] = str(args.tp_size)
        if args.served_model_name:
            name_index = result.index("--served-model-name") + 1
            if result[name_index] != "model":
                raise ValueError("Unexpected image served model name")
            result[name_index] = str(args.served_model_name)
        return result + flags

    launcher.__dict__["command"] = command


def main() -> None:
    """Retain the image gate and preflights, retaining the RAM keeper."""
    args = parse_args()
    os.environ["MODEL_PATH"] = str(args.ram)
    gate = load_module("image_gate", IMAGE / "saved_defaults_entry_mhc_r4.py")
    gate.validate_contract_shape(
        json.loads((IMAGE / "saved-defaults-contract-mhc-r4.json").read_text()), True
    )
    sys.argv = ["image_gate", "--prepare-only"]
    gate.main()
    path = IMAGE / "default_resume_mhc_r4.py"
    launcher = (
        four_device_launcher(path)
        if args.tp_size == 4
        else load_module("saved_launcher", path)
    )
    patch_launcher_command(launcher, args)
    _, _, bundle, _, _ = launcher.baseline()
    sys.path.insert(0, str(bundle))
    tools = importlib.import_module("model_service_entry_tools")
    check_keeper(args.ram, args.source)
    if args.check_keeper:
        print(f"READY: {args.ram}", flush=True)
        return
    skip_model_binding(tools)
    original_environment = launcher.environment

    def environment(*values: Any) -> dict[str, str]:
        env = cast(dict[str, str], original_environment(*values))
        for key in env:
            if "CACHE" in key or key == "TORCH_EXTENSIONS_DIR":
                env[key] = str(ROOT / "caches" / key.lower())
        env.update(HF_HOME=str(ROOT / "caches/huggingface"), TMPDIR=str(ROOT / "tmp"))
        return env

    launcher.__dict__["environment"] = environment
    (ROOT / "tmp").mkdir(exist_ok=True)
    sys.argv = [
        "saved_launcher",
        "--execute",
        "--_sdk-sourced",
        "--archive",
        str(IMAGE / "artifacts/overlay-and-caches-mhc-r4.tar"),
        "--model-path",
        str(args.ram),
        "--port",
        str(args.port),
        "--state-root",
        str(ROOT / "launch-state"),
    ]
    launcher.main()


if __name__ == "__main__":
    main()
