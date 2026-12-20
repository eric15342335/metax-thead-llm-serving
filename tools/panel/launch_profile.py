"""Inspect the running C550 engine to recover the dsctl profile behind an API alias."""

import os
from pathlib import Path

BASE = "/root/deepseek-w8a8"


def read_int(raw: str) -> int | None:
    """Read a non-negative integer PID file, or None when absent or invalid."""
    try:
        return int(Path(raw).read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def _engine_running(engine: str, pid: int) -> bool:
    try:
        os.kill(pid, 0)
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return False
    argv = [part.decode("utf-8", "replace") for part in raw.split(b"\x00") if part]
    if engine == "vllm":
        return "serve" in argv and any(part.endswith("vllm") for part in argv)
    if engine == "sglang":
        return any(part.endswith("sglang.launch_server") for part in argv)
    return any(part.endswith("sglang.multimodal_gen") for part in argv)


def _launched_with(
    logs: Path, pid: int, log_prefix: str, pid_file_mtime: float
) -> float | None:
    try:
        stdout = os.readlink(f"/proc/{pid}/fd/1")
    except OSError:
        stdout = ""
    candidates = sorted(
        logs.glob(log_prefix), key=lambda p: p.stat().st_mtime, reverse=True
    )
    for log in candidates[:5]:
        try:
            log_mtime = log.stat().st_mtime
        except OSError:
            continue
        if stdout == str(log) or abs(log_mtime - pid_file_mtime) <= 15:
            return log_mtime
    return None


def read_launch_profile(base: str = BASE) -> str | None:
    """Return the dsctl profile for the live engine; None for a manual server."""
    root = Path(base)
    logs = root / "logs"
    matches: list[tuple[float, str]] = []
    for pid_file in logs.glob("*.pid"):
        engine, _, profile = pid_file.stem.partition("-")
        if engine not in ("vllm", "sglang", "diffusion"):
            continue
        if not profile or not (root / "models" / f"{profile}.env").is_file():
            continue
        pid = read_int(str(pid_file))
        if pid is None or not _engine_running(engine, pid):
            continue
        try:
            pid_mtime = pid_file.stat().st_mtime
            log_mtime = _launched_with(logs, pid, f"{engine}-20*.log", pid_mtime)
        except OSError:
            continue
        if log_mtime is not None:
            matches.append((log_mtime, profile))
    return max(matches)[1] if matches else None


_STATUS_PROBE = r"""
import json, os, re, subprocess, time, urllib.request
from datetime import datetime, timezone
from pathlib import Path

t0 = time.monotonic()
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

def http_text(url, timeout=3):
    try:
        with opener.open(url, timeout=timeout) as resp:
            return resp.read().decode("utf-8", "replace")
    except Exception:
        return None

def parse_metric(text, name):
    pat = re.compile(
        r"^" + re.escape(name) + r"(?:\{([^}]*)\})?\s+([0-9.eE+-]+)$", re.M
    )
    first = None
    for labels, val in pat.findall(text):
        num = float(val)
        if 'tp_rank="0"' in labels:
            return num
        if first is None:
            first = num
    return first

def read_int(path):
    try:
        raw = Path(path).read_text(encoding="utf-8").strip()
        return int(raw) if raw.isdigit() else None
    except OSError:
        return None

def read_hbm():
    try:
        out = subprocess.check_output(
            ["mx-smi", "--show-memory"], text=True, stderr=subprocess.DEVNULL, timeout=5
        )
    except Exception:
        return {"source": None, "gpus": 0, "used_gib_avg": None, "total_gib_avg": None,
                "used_gib_total": None, "total_gib_total": None, "pct": None}
    used = [int(v) for v in re.findall(r"vis_vram used\s*:\s*(\d+)\s*KB", out)]
    total = [int(v) for v in re.findall(r"vis_vram total\s*:\s*(\d+)\s*KB", out)]
    if not total or len(used) != len(total):
        return {"source": "mx-smi", "gpus": 0, "used_gib_avg": None,
                "total_gib_avg": None, "used_gib_total": None,
                "total_gib_total": None, "pct": None}
    kb_to_gib = 1024.0 * 1024.0
    u_sum, t_sum, n = sum(used), sum(total), len(total)
    return {
        "source": "mx-smi", "gpus": n,
        "used_gib_avg": round(u_sum / n / kb_to_gib, 1),
        "total_gib_avg": round(t_sum / n / kb_to_gib, 1),
        "used_gib_total": round(u_sum / kb_to_gib, 1),
        "total_gib_total": round(t_sum / kb_to_gib, 1),
        "pct": round(100.0 * u_sum / t_sum, 1) if t_sum else None,
    }

def read_governor():
    vals = set()
    for p in Path("/sys/devices/system/cpu").glob("cpu*/cpufreq/scaling_governor"):
        try:
            vals.add(p.read_text(encoding="utf-8").strip())
        except OSError:
            continue
    return ",".join(sorted(v for v in vals if v)) or None
def read_ram_keepers():
    keepers = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            raw = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        if b"ram_stage.py" not in raw:
            continue
        parts = [p.decode("utf-8", "replace") for p in raw.split(b"\x00") if p]
        idx = next((i for i, p in enumerate(parts) if p.endswith("ram_stage.py")), None)
        if idx is None or idx + 1 >= len(parts):
            continue
        name = Path(parts[idx + 1]).name
        if name.startswith("model-ram-"):
            name = name[len("model-ram-"):]
        name = re.sub(r"-\d{8}-\d{6}$", "", name)
        keepers.append({"pid": int(entry.name), "name": name})
    keepers.sort(key=lambda item: item["pid"])
    return keepers
def read_watch():
    base = Path("/root/deepseek-w8a8/logs")
    stopped, pid = (base / "stopped").exists(), read_int(base / "watch.pid")
    if pid is not None:
        try:
            return os.kill(pid, 0) or {"running": True, "pid": pid, "stopped": stopped}
        except OSError:
            pass
    return {"running": False, "pid": None, "stopped": stopped}
__LAUNCH_PROFILE__
models_raw = http_text("http://127.0.0.1:8000/v1/models")
model_id = None
sglang_up = False
if models_raw:
    try:
        model_id = json.loads(models_raw)["data"][0]["id"]
        sglang_up = True
    except Exception:
        pass
if not sglang_up:
    sglang_up = http_text("http://127.0.0.1:8000/health") is not None

m_raw = http_text("http://127.0.0.1:8000/metrics", timeout=4) if sglang_up else None
running_reqs = parse_metric(m_raw, "sglang:num_running_reqs") if m_raw else None
queue_reqs = parse_metric(m_raw, "sglang:num_queue_reqs") if m_raw else None
kv_mem_gb = parse_metric(m_raw, "sglang:kv_cache_memory_usage_gb") if m_raw else None
embed_up = http_text("http://127.0.0.1:8001/health", timeout=2) is not None
cur_b = read_int("/sys/fs/cgroup/memory.current")
max_b = read_int("/sys/fs/cgroup/memory.max")
gib = float(1024 ** 3)
free_b = (max_b - cur_b) if (cur_b is not None and max_b is not None) else None
ram = {
    "current_gib": round(cur_b / gib, 1) if cur_b is not None else None,
    "max_gib": round(max_b / gib, 1) if max_b is not None else None,
    "free_gib": round(free_b / gib, 1) if free_b is not None else None,
}
result = {
    "reachable": True, "hostname": os.uname().nodename,
    "collected_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "latency_ms": int((time.monotonic() - t0) * 1000),
    "sglang": {
        "up": sglang_up, "model": model_id,
        "profile": read_launch_profile(),
        "running_reqs": int(running_reqs) if running_reqs is not None else None,
        "queue_reqs": int(queue_reqs) if queue_reqs is not None else None,
        "kv_cache_memory_gb": round(kv_mem_gb, 2) if kv_mem_gb is not None else None,
    },
    "embed": {"up": embed_up}, "watch": read_watch(), "hbm": read_hbm(), "ram": ram,
    "governor": read_governor(), "ram_keepers": read_ram_keepers(),
}
print(json.dumps(result))
"""

# Embed only the typed helpers above, not this probe template or its expansion.
_PROFILE_HELPERS = (
    Path(__file__).read_text(encoding="utf-8").split("\n_STATUS_PROBE = ", 1)[0]
)
REMOTE_STATUS_SCRIPT = _STATUS_PROBE.replace("__LAUNCH_PROFILE__", _PROFILE_HELPERS)
