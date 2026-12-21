"""Local control-plane backend for the MetaX C550 SGLang/vLLM fleet.

Reuses repository scripts (`deploy.sh`, `bootstrap.sh`, `dsctl.sh`, `embed.sh`,
`pull-server-logs.sh`, and `kv_spec_report.py`) over Windows OpenSSH and Git Bash.
"""

from __future__ import annotations

import json
import os
import queue
import re
import shlex
import subprocess
import threading
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import launch_profile

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
SERVER_ENV_PATH = WORKSPACE_ROOT / "server.env"
MODELS_DIR = WORKSPACE_ROOT / "serve" / "c550" / "models"
NODES_PATH = WORKSPACE_ROOT / ".private" / "panel-nodes.json"
REMOTE_BASE = "/root/deepseek-w8a8"
SSH_EXE = r"C:\Windows\System32\OpenSSH\ssh.exe"
SCP_EXE = r"C:\Windows\System32\OpenSSH\scp.exe"
BASH_EXE = r"C:\Program Files\Git\bin\bash.exe"

SSH_BASE_OPTS = (
    "-o ControlMaster=no -o BatchMode=yes "
    "-o StrictHostKeyChecking=accept-new -o ClearAllForwardings=yes"
).split()

PROFILE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
ENV_LINE_RE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$")
ENV_KEYS = ("SERVER", "MODEL_STORE", "DEFAULT_MODEL")
MAX_LOG_LINES = 4000
MAX_JOBS = 40

PROFILE_ACTIONS = frozenset({"push_env", "stage", "start", "restart", "test"})
PORT_ACTIONS = frozenset(
    (
        "deploy bootstrap push_env stage start stop restart test status "
        "abort_all embed_setup embed_start embed_stop embed_status"
    ).split()
)
MULTI_PORT_ACTIONS = frozenset({"pull_logs_dry", "pull_logs_apply"})
VALID_ACTIONS = PORT_ACTIONS | MULTI_PORT_ACTIONS

REMOTE_STATUS_SCRIPT = launch_profile.REMOTE_STATUS_SCRIPT

REMOTE_KV_SPEC_SCRIPT = r"""
import json, re, subprocess, urllib.request
from pathlib import Path

BASE_COLLECTOR = "/root/deepseek-w8a8/kv_spec_report.py"
METRICS_URL = "http://127.0.0.1:8000/metrics"
SERIES_RE = re.compile(r"^([a-zA-Z_:][^\s{]*)(?:\{([^}]*)\})?\s+([0-9.eE+-]+)$", re.M)
LABEL_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="([^"]*)"')
V4_RE = re.compile(
    r"(?:\bTP(\d+)\b.*?)?Allocating\s+([0-9.]+)\s+GB host memory "
    r"for V4 paged pool '([^']+)'"
    r"(?:\s+\(layers=(\d+),\s*pages=(\d+),\s*item_bytes=(\d+)"
    r"(?:,\s*layout=([^)]+))?\))?"
)

if not Path(BASE_COLLECTOR).is_file():
    msg = f"Missing {BASE_COLLECTOR}; run bootstrap --update first"
    print(json.dumps({"error": msg}))
    raise SystemExit(0)

proc = subprocess.run(
    ["python3", BASE_COLLECTOR],
    capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=45,
)
if proc.returncode != 0:
    msg = (proc.stderr or proc.stdout).strip().splitlines()
    print(json.dumps({"error": msg[-1] if msg else "kv_spec_report.py failed"}))
    raise SystemExit(0)

data = json.loads(proc.stdout)
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
metrics = ""
try:
    with opener.open(METRICS_URL, timeout=15) as resp:
        metrics = resp.read().decode("utf-8", "replace")
except Exception:
    pass

series = [
    (n, dict(LABEL_RE.findall(l)), float(v))
    for n, l, v in SERIES_RE.findall(metrics)
]

def pick_tp0(name, **extra):
    want = {"tp_rank": "0", **extra}
    for s_name, labels, val in series:
        if s_name == name and want.items() <= labels.items():
            return val
    return None

l1 = data.setdefault("l1", {})
l1["max_total_num_tokens"] = pick_tp0("sglang:max_total_num_tokens")
l1["max_total_num_tokens_swa"] = pick_tp0("sglang:max_total_num_tokens_swa")

modes = ("device_hit", "host_hit", "storage_hit", "input")
eff = {m: pick_tp0("sglang:prefill_effective_tokens_total", mode=m) for m in modes}
present = [v for v in eff.values() if v is not None]
eff_total = sum(present) if present else None
hits = sum(eff[m] or 0.0 for m in ("device_hit", "host_hit", "storage_hit"))
pf = data.setdefault("prefill", {})
pf["cache_hit_rate_gauge"] = pick_tp0("sglang:cache_hit_rate")
def mode_rate(key):
    val = eff[key]
    return (val / eff_total) if eff_total and val is not None else None

pf["effective_tokens"] = {
    **eff, "total": eff_total,
    "hit_rate": (hits / eff_total) if eff_total else None,
    "device_hit_rate": mode_rate("device_hit"),
    "host_hit_rate": mode_rate("host_hit"),
    "storage_hit_rate": mode_rate("storage_hit"),
}
log_path, pools, ranks = Path(data.get("log", "")), {}, set()
if log_path.is_file():
    with log_path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if "V4 paged pool" not in line:
                continue
            m = V4_RE.search(line)
            if not m:
                continue
            tp, gb, pname, layers, pages, item_bytes, layout = m.groups()
            if tp is not None:
                ranks.add(int(tp))
            if pname not in pools or tp == "0":
                pools[pname] = {
                    "name": pname, "gb_per_rank": float(gb),
                    "layers": int(layers) if layers else None,
                    "pages": int(pages) if pages else None,
                    "item_bytes": int(item_bytes) if item_bytes else None,
                    "layout": layout,
                }
l2 = data.setdefault("l2", {})
l2["v4_paged_pools"] = list(pools.values())
l2["v4_tp_ranks"] = len(ranks) if ranks else None
if pools:
    per_rank = round(sum(p["gb_per_rank"] for p in pools.values()), 2)
    l2["v4_host_gb_per_rank"] = per_rank
    l2["v4_host_gb_total"] = round(per_rank * len(ranks), 2) if ranks else None
    if l2.get("host_gb") is None:
        l2["host_gb"] = per_rank

spec = data.setdefault("spec", {})
launch_args = spec.get("launch_args") or {}
info = {}
try:
    with opener.open("http://127.0.0.1:8000/get_server_info", timeout=3) as resp:
        info = json.loads(resp.read().decode("utf-8", "replace"))
except Exception:
    pass
max_cg = info.get("max_cuda_graph_bs")
if max_cg is None:
    max_cg = launch_args.get("--cuda-graph-max-bs")
if max_cg is None:
    cg_list = info.get("cuda_graph_bs")
    if isinstance(cg_list, list) and cg_list:
        try:
            max_cg = max(int(x) for x in cg_list)
        except Exception:
            max_cg = None
max_rr = info.get("max_running_requests")
if max_rr is None:
    max_rr = launch_args.get("--max-running-requests")
spec["max_cuda_graph_bs"] = int(max_cg) if max_cg is not None else None
spec["max_running_requests"] = int(max_rr) if max_rr is not None else None
print(json.dumps(data))
"""

REMOTE_LOG_TAIL_SCRIPT = r"""
import json, sys
from datetime import datetime, timezone
from pathlib import Path

n = max(1, min(1000, int(sys.argv[1])))
logs = sorted(
    Path("/root/deepseek-w8a8/logs").glob("sglang-*.log"),
    key=lambda p: p.stat().st_mtime,
)
if not logs:
    print(json.dumps({"log": None, "lines": [], "error": "No sglang-*.log found"}))
    raise SystemExit(0)
target = logs[-1]
st = target.stat()
with target.open(encoding="utf-8", errors="replace") as fh:
    from collections import deque
    tail = [line.rstrip("\r\n") for line in deque(fh, maxlen=n)]
mtime_iso = datetime.fromtimestamp(st.st_mtime, timezone.utc).isoformat(
    timespec="seconds"
)
print(json.dumps({
    "log": str(target),
    "size_bytes": st.st_size,
    "mtime_utc": mtime_iso,
    "lines": tail,
}))
"""

REMOTE_ABORT_ALL_SCRIPT = r"""
import json, re, sys, urllib.error, urllib.request
from pathlib import Path

BASE = Path("/root/deepseek-w8a8")
profile = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] else None

def find_flag(argv, flag):
    for i, part in enumerate(argv):
        if part == flag and i + 1 < len(argv):
            return argv[i + 1]
        if part.startswith(flag + "="):
            return part.split("=", 1)[1]
    return None

def scan_live_sglang():
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            raw = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        if b"sglang.launch_server" not in raw:
            continue
        argv = [p.decode("utf-8", "replace") for p in raw.split(b"\x00") if p]
        return (
            find_flag(argv, "--port"),
            find_flag(argv, "--admin-api-key"),
            find_flag(argv, "--api-key"),
        )
    return None, None, None

def scan_profile_env(name):
    if not name:
        return None, None, None
    path = BASE / "models" / f"{name}.env"
    if not path.is_file():
        return None, None, None
    text = path.read_text(encoding="utf-8", errors="replace")
    port = admin_key = api_key = None
    m = re.search(
        r"^\s*(?:export\s+)?PORT=(?:\$\{PORT:-(\d+)\}|[\"']?(\d+))", text, re.M
    )
    if m:
        port = m.group(1) or m.group(2)
    m = re.search(r"--admin-api-key(?:=|\s+)[\"']?([^\s\"')]+)", text)
    if m and not m.group(1).startswith("$"):
        admin_key = m.group(1)
    m = re.search(r"(?<!admin-)--api-key(?:=|\s+)[\"']?([^\s\"')]+)", text)
    if m and not m.group(1).startswith("$"):
        api_key = m.group(1)
    if not admin_key:
        m = re.search(r"^\s*(?:export\s+)?ADMIN_API_KEY=[\"']?([^\s\"']+)", text, re.M)
        if m and not m.group(1).startswith("$"):
            admin_key = m.group(1)
    if not api_key:
        m = re.search(
            r"^\s*(?:export\s+)?(?:SGLANG_)?API_KEY=[\"']?([^\s\"']+)", text, re.M
        )
        if m and not m.group(1).startswith("$"):
            api_key = m.group(1)
    return port, admin_key, api_key

l_port, l_admin, l_api = scan_live_sglang()
p_port, p_admin, p_api = scan_profile_env(profile)
port_raw = l_port or p_port or "8000"
port = int(port_raw) if str(port_raw).isdigit() else 8000

key = None
auth_source = "none"
if l_admin:
    key, auth_source = l_admin, "live --admin-api-key"
elif l_api:
    key, auth_source = l_api, "live --api-key"
elif p_admin:
    key, auth_source = p_admin, f"profile {profile} admin-api-key"
elif p_api:
    key, auth_source = p_api, f"profile {profile} api-key"

url = f"http://127.0.0.1:{port}/abort_request"
headers = {"Content-Type": "application/json"}
if key:
    headers["Authorization"] = f"Bearer {key}"
req = urllib.request.Request(
    url, data=b'{"abort_all": true}', headers=headers, method="POST"
)
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
print(f"POST {url} (auth: {auth_source})")
try:
    with opener.open(req, timeout=30) as resp:
        body = resp.read().decode("utf-8", "replace").strip()
        print(f"HTTP {resp.status}")
        if body:
            print(body)
except urllib.error.HTTPError as exc:
    body = exc.read().decode("utf-8", "replace").strip()
    print(f"HTTP {exc.code}: {exc.reason}")
    if body:
        print(body)
    raise SystemExit(1)
except Exception as exc:
    print(f"ERROR: {exc}")
    raise SystemExit(1)
"""

_NODES_LOCK = threading.Lock()


@dataclass(frozen=True)
class ServerConfig:
    """Subset of `server.env` needed by the local control plane."""

    server: str
    model_store: str
    default_model: str


@dataclass(frozen=True)
class ActionRequest:
    """Validated user request fields for one control-plane action."""

    action: str
    port: int | None = None
    ports: list[int] | None = None
    profile: str | None = None
    no_embed: bool = False


@dataclass(frozen=True)
class ActionSpec:
    """Concrete local subprocess invocation for one validated action."""

    action: str
    argv: list[str]
    display_command: str
    env: dict[str, str]
    port: int | None
    ports: list[int]
    profile: str | None


@dataclass(frozen=True)
class _JobMeta:
    """Immutable metadata identifying one background job."""

    job_id: str
    action: str
    port: int | None
    ports: list[int]
    profile: str | None
    display_command: str


@dataclass
class _JobRuntime:
    """Mutable lifecycle status and timing for one background job."""

    status: str = "running"
    exit_code: int | None = None
    started_at: float = field(default_factory=time.time)
    ended_at: float | None = None
    stop_requested: bool = False


@dataclass
class _JobIO:
    """Synchronized output buffer, SSE subscribers and process handle."""

    lines: deque[str] = field(default_factory=lambda: deque(maxlen=MAX_LOG_LINES))
    subscribers: list[queue.Queue[tuple[str, str] | None]] = field(default_factory=list)
    proc: subprocess.Popen[str] | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


@dataclass
class _JobState:
    """Mutable live state of a background job."""

    meta: _JobMeta
    runtime: _JobRuntime = field(default_factory=_JobRuntime)
    io: _JobIO = field(default_factory=_JobIO)

    def snapshot(self) -> dict[str, Any]:
        """Serializable metadata summary without internal queues or handles."""
        rt = self.runtime
        meta = self.meta
        end = rt.ended_at if rt.ended_at is not None else time.time()
        return {
            "job_id": meta.job_id,
            "action": meta.action,
            "port": meta.port,
            "ports": meta.ports,
            "profile": meta.profile,
            "display_command": meta.display_command,
            "status": rt.status,
            "exit_code": rt.exit_code,
            "started_at": rt.started_at,
            "ended_at": rt.ended_at,
            "elapsed_s": round(max(0.0, end - rt.started_at), 1),
            "line_count": len(self.io.lines),
        }


def load_server_config(path: Path = SERVER_ENV_PATH) -> ServerConfig:
    """Read SERVER, MODEL_STORE and DEFAULT_MODEL from `server.env` safely."""
    values: dict[str, str] = {}
    if path.is_file():
        for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            match = ENV_LINE_RE.match(line)
            if not match or match.group(1) not in ENV_KEYS:
                continue
            val = match.group(2).strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
                val = val[1:-1]
            values[match.group(1)] = val
    return ServerConfig(
        server=values.get("SERVER", ""),
        model_store=values.get("MODEL_STORE", ""),
        default_model=values.get("DEFAULT_MODEL", ""),
    )


def list_profiles(models_dir: Path = MODELS_DIR) -> list[str]:
    """Return sorted profile stems from `serve/c550/models/*.env`."""
    if not models_dir.is_dir():
        return []
    return sorted(p.stem for p in models_dir.glob("*.env") if p.is_file())


def validate_port(raw: object) -> int:
    """Validate an SSH port integer in 1..65535."""
    if isinstance(raw, bool):
        raise ValueError("Port must be an integer between 1 and 65535")
    text = str(raw).strip()
    if not text.isascii() or not text.isdigit():
        raise ValueError(f"Invalid port: {raw!r}")
    port = int(text)
    if not 1 <= port <= 65535:
        raise ValueError(f"Port out of range (1-65535): {port}")
    return port


def validate_ports(raw: object) -> list[int]:
    """Validate a comma-separated string or list of SSH ports, preserving order."""
    if isinstance(raw, str):
        items: list[object] = [part for part in raw.split(",") if part.strip()]
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError("Ports must be a list or comma-separated string")
    seen: list[int] = []
    for item in items:
        port = validate_port(item)
        if port not in seen:
            seen.append(port)
    if not seen:
        raise ValueError("At least one port is required")
    return seen


def validate_profile(raw: object, profiles: list[str] | None = None) -> str:
    """Ensure `raw` matches an existing `serve/c550/models/<profile>.env` stem."""
    if not isinstance(raw, str):
        raise ValueError("Profile name must be a string")
    name = raw.strip()
    if not name or not PROFILE_NAME_RE.match(name):
        raise ValueError(f"Invalid profile name: {raw!r}")
    allowed = profiles if profiles is not None else list_profiles()
    if name not in allowed:
        raise ValueError(f"Unknown profile: {name}")
    return name


def validate_label(raw: object, port: int) -> str:
    """Normalize a node label to a short plain string."""
    if raw is None:
        return f"node-{port}"
    text = " ".join(str(raw).split()).strip()
    if not text:
        return f"node-{port}"
    if len(text) > 64:
        raise ValueError("Label must be 64 characters or fewer")
    return text


def load_nodes(path: Path = NODES_PATH) -> list[dict[str, Any]]:
    """Load saved fleet nodes from `.private/panel-nodes.json`."""
    with _NODES_LOCK:
        if not path.is_file():
            return []
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        if not isinstance(data, list):
            return []
        nodes: list[dict[str, Any]] = []
        for entry in data:
            if not isinstance(entry, dict) or "port" not in entry:
                continue
            try:
                port = validate_port(entry["port"])
            except ValueError:
                continue
            nodes.append(
                {"port": port, "label": validate_label(entry.get("label"), port)}
            )
        return nodes


def save_nodes(nodes: list[dict[str, Any]], path: Path = NODES_PATH) -> None:
    """Persist fleet nodes atomically to `.private/panel-nodes.json`."""
    with _NODES_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(nodes, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)


def upsert_node(port: int, label: str, path: Path = NODES_PATH) -> list[dict[str, Any]]:
    """Add a node or update the label for an existing port."""
    nodes = load_nodes(path)
    for node in nodes:
        if node["port"] == port:
            node["label"] = label
            save_nodes(nodes, path)
            return nodes
    nodes.append({"port": port, "label": label})
    save_nodes(nodes, path)
    return nodes


def delete_node(port: int, path: Path = NODES_PATH) -> list[dict[str, Any]]:
    """Remove a registered port from `.private/panel-nodes.json`."""
    nodes = [node for node in load_nodes(path) if node["port"] != port]
    save_nodes(nodes, path)
    return nodes


def clean_win_env() -> dict[str, str]:
    """Strip Unix-socket SSH_AUTH_SOCK so Windows OpenSSH uses its named-pipe agent."""
    env = dict(os.environ)
    sock = env.get("SSH_AUTH_SOCK", "")
    if sock and r"\pipe" not in sock.lower():
        env.pop("SSH_AUTH_SOCK", None)
    return env


def to_posix_path(path: Path) -> str:
    """Convert a Windows drive path (`C:\\...`) to Git Bash POSIX form (`/c/...`)."""
    resolved = path.resolve()
    drive = resolved.drive.rstrip(":").lower()
    if drive:
        return "/" + drive + "/" + "/".join(resolved.parts[1:])
    return resolved.as_posix()


def _creation_flags() -> int:
    return int(getattr(subprocess, "CREATE_NO_WINDOW", 0))


def _ssh_argv(
    cfg: ServerConfig, port: int, remote_cmd: str, connect_timeout: int = 8
) -> list[str]:
    if not cfg.server:
        raise ValueError("SERVER is not configured in server.env")
    return [
        SSH_EXE,
        "-T",
        "-p",
        str(port),
        *SSH_BASE_OPTS,
        "-o",
        f"ConnectTimeout={connect_timeout}",
        cfg.server,
        remote_cmd,
    ]


def _run_ssh_python(
    cfg: ServerConfig,
    port: int,
    script: str,
    args: list[str] | None = None,
    timeout: int = 25,
) -> dict[str, Any]:
    remote = "python3 -"
    if args:
        remote = "python3 - " + " ".join(shlex.quote(arg) for arg in args)
    argv = _ssh_argv(cfg, port, remote, connect_timeout=8)
    try:
        proc = subprocess.run(
            argv,
            input=script,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            env=clean_win_env(),
            creationflags=_creation_flags(),
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"error": f"SSH timed out after {timeout}s"}
    except OSError as exc:
        return {"error": f"Failed to run ssh.exe: {exc}"}
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip().splitlines()
        msg = detail[-1] if detail else f"SSH exited {proc.returncode}"
        return {"error": msg}
    start = proc.stdout.find("{")
    if start < 0:
        return {"error": "Remote script returned no JSON"}
    try:
        parsed = json.loads(proc.stdout[start:])
    except json.JSONDecodeError as exc:
        return {"error": f"Invalid JSON from remote host: {exc}"}
    return parsed if isinstance(parsed, dict) else {"error": "Unexpected JSON shape"}


def fetch_node_status(cfg: ServerConfig, port: int) -> dict[str, Any]:
    """Collect live read-only status from one C550 node over SSH."""
    data = _run_ssh_python(cfg, port, REMOTE_STATUS_SCRIPT, timeout=20)
    if "error" in data and not data.get("reachable"):
        return {"port": port, "reachable": False, "error": data["error"]}
    data["port"] = port
    return data


def fetch_fleet_status(cfg: ServerConfig, ports: list[int]) -> list[dict[str, Any]]:
    """Probe multiple ports concurrently and return results in requested order."""
    if not ports:
        return []
    workers = min(8, len(ports))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda p: fetch_node_status(cfg, p), ports))


def fetch_kv_spec(cfg: ServerConfig, port: int) -> dict[str, Any]:
    """Run remote `kv_spec_report.py` and enrich DSv4.1 SGLang 1.0.0 fields."""
    data = _run_ssh_python(cfg, port, REMOTE_KV_SPEC_SCRIPT, timeout=60)
    data["port"] = port
    return data


def fetch_log_tail(cfg: ServerConfig, port: int, lines: int = 150) -> dict[str, Any]:
    """Fetch trailing lines of the newest `sglang-*.log` on one server."""
    clamped = max(1, min(1000, lines))
    data = _run_ssh_python(
        cfg, port, REMOTE_LOG_TAIL_SCRIPT, [str(clamped)], timeout=25
    )
    data["port"] = port
    return data


def _verify_lf_env(profile: str) -> Path:
    env_path = MODELS_DIR / f"{profile}.env"
    if not env_path.is_file():
        raise ValueError(f"Profile file not found: {env_path.name}")
    if b"\r" in env_path.read_bytes():
        raise ValueError(
            f"serve/c550/models/{profile}.env uses CRLF line endings; convert to LF"
        )
    return env_path


def _pull_logs_script(ws_posix: str, apply: bool, ports: list[int]) -> tuple[str, str]:
    flag = "--apply " if apply else ""
    port_args = " ".join(str(p) for p in ports)
    display = f"bash serve/c550/pull-server-logs.sh {flag}{port_args}"
    script = (
        f"set -euo pipefail; cd {shlex.quote(ws_posix)}; "
        "if [ -S /tmp/zjc-agent.sock ] && "
        "SSH_AUTH_SOCK=/tmp/zjc-agent.sock ssh-add -l >/dev/null 2>&1; then "
        f"exec bash serve/c550/pull-server-logs.sh {flag}{port_args}; "
        "fi; "
        "wrap=$(mktemp /tmp/panel-ssh-XXXXXX); "
        "trap 'rm -f \"$wrap\"' EXIT; "
        "printf '#!/bin/sh\\nunset SSH_AUTH_SOCK\\n"
        'exec /c/Windows/System32/OpenSSH/ssh.exe "$@"\\n\' > "$wrap"; '
        'chmod +x "$wrap"; '
        f'SSH="$wrap" bash serve/c550/pull-server-logs.sh {flag}{port_args}'
    )
    return script, display


def _abort_all_cmd(profile: str | None) -> tuple[str, str]:
    q_script = shlex.quote(REMOTE_ABORT_ALL_SCRIPT)
    cmd = f"python3 -c {q_script}"
    if profile:
        cmd += f" {shlex.quote(profile)}"
    label = "POST /abort_request {abort_all: true}"
    if profile:
        label += f" ({profile})"
    return cmd, label


def _remote_action_cmd(action: str, profile: str | None) -> tuple[str, str]:
    q_prof = shlex.quote(profile) if profile else ""
    if action == "abort_all":
        return _abort_all_cmd(profile)
    if action == "restart":
        cmd = (
            f"set -euo pipefail; {REMOTE_BASE}/dsctl.sh stop; "
            "stopped=0; "
            "for i in $(seq 1 30); do "
            "if ! cat /proc/net/tcp /proc/net/tcp6 2>/dev/null | "
            "awk '$2 ~ /:1F40$/ && $4 == \"0A\" { f=1 } END { exit !f }'; then "
            "stopped=1; break; fi; sleep 1; done; "
            'if [ "$stopped" != 1 ]; then '
            'echo "ERROR: port 8000 still in LISTEN after 30s" >&2; exit 1; fi; '
            f"{REMOTE_BASE}/dsctl.sh start {q_prof}"
        )
        return cmd, (
            f"dsctl.sh stop -> wait :8000 down (<=30s) -> dsctl.sh start {profile}"
        )
    table: dict[str, tuple[str, str]] = {
        "stage": (
            f"{REMOTE_BASE}/dsctl.sh stage {q_prof}",
            f"dsctl.sh stage {profile}",
        ),
        "start": (
            f"{REMOTE_BASE}/dsctl.sh start {q_prof}",
            f"dsctl.sh start {profile}",
        ),
        "stop": (f"{REMOTE_BASE}/dsctl.sh stop", "dsctl.sh stop"),
        "test": (f"{REMOTE_BASE}/dsctl.sh test {q_prof}", f"dsctl.sh test {profile}"),
        "status": (f"{REMOTE_BASE}/dsctl.sh status", "dsctl.sh status"),
        "embed_setup": (
            f"bash -c '. {REMOTE_BASE}/server.env && "
            f'bash {REMOTE_BASE}/embeddinggemma-2/setup.sh "$MODEL_STORE"\'',
            "bash -c '. /root/deepseek-w8a8/server.env && "
            'bash /root/deepseek-w8a8/embeddinggemma-2/setup.sh "$MODEL_STORE"\'',
        ),
        "embed_start": (
            f"bash {REMOTE_BASE}/embeddinggemma-2/embed.sh start",
            "embeddinggemma-2/embed.sh start",
        ),
        "embed_stop": (
            f"bash {REMOTE_BASE}/embeddinggemma-2/embed.sh stop",
            "embeddinggemma-2/embed.sh stop",
        ),
        "embed_status": (
            f"bash {REMOTE_BASE}/embeddinggemma-2/embed.sh status",
            "embeddinggemma-2/embed.sh status",
        ),
    }
    return table[action]


def _bash_spec(
    req: ActionRequest,
    script: str,
    display: str,
    ports: list[int],
    profile: str | None = None,
) -> ActionSpec:
    port = None if req.action in MULTI_PORT_ACTIONS else ports[0]
    return ActionSpec(
        req.action,
        [BASH_EXE, "-c", script],
        display,
        clean_win_env(),
        port,
        ports,
        profile,
    )


def _push_env_spec(cfg: ServerConfig, port: int, profile: str) -> ActionSpec:
    local_env = _verify_lf_env(profile)
    remote_env = f"{REMOTE_BASE}/models/{profile}.env"
    display = f"scp.exe -P {port} serve/c550/models/{profile}.env $SERVER:{remote_env}"
    argv = [
        SCP_EXE,
        "-P",
        str(port),
        *SSH_BASE_OPTS,
        "-o",
        "ConnectTimeout=10",
        str(local_env),
        f"{cfg.server}:{remote_env}",
    ]
    return ActionSpec("push_env", argv, display, clean_win_env(), port, [port], profile)


def _resolve_action_profile(cfg: ServerConfig, req: ActionRequest) -> str | None:
    if req.action in PROFILE_ACTIONS or req.action in {"deploy", "bootstrap"}:
        return validate_profile(
            req.profile or cfg.default_model, list_profiles(MODELS_DIR)
        )
    if req.action == "abort_all" and req.profile:
        return validate_profile(req.profile, list_profiles(MODELS_DIR))
    return None


def build_action_spec(cfg: ServerConfig, req: ActionRequest) -> ActionSpec:
    """Validate inputs and construct a safe subprocess spec for a supported action."""
    if not cfg.server:
        raise ValueError("SERVER is not configured in server.env")
    action = req.action
    if action not in VALID_ACTIONS:
        raise ValueError(f"Unsupported action: {action}")
    ws_posix = to_posix_path(WORKSPACE_ROOT)
    if action in MULTI_PORT_ACTIONS:
        target_ports = validate_ports(req.ports if req.ports is not None else [])
        script, display = _pull_logs_script(
            ws_posix, action == "pull_logs_apply", target_ports
        )
        return _bash_spec(req, script, display, target_ports)

    port = validate_port(req.port)
    profile = _resolve_action_profile(cfg, req)
    if action in {"deploy", "bootstrap"}:
        script, flag = (
            ("deploy.sh", " --no-embed" if req.no_embed else "")
            if action == "deploy"
            else ("bootstrap.sh", " --update")
        )
        q_prof = shlex.quote(profile or "")
        cmd = f"PORT={port} PROFILE={q_prof} bash serve/c550/{script}{flag}"
        return _bash_spec(
            req,
            f"set -euo pipefail; cd {shlex.quote(ws_posix)}; {cmd}",
            f"PORT={port} PROFILE={profile} bash serve/c550/{script}{flag}",
            [port],
            profile,
        )
    if action == "push_env":
        assert profile is not None
        return _push_env_spec(cfg, port, profile)
    remote_cmd, short_label = _remote_action_cmd(action, profile)
    argv = _ssh_argv(cfg, port, remote_cmd, connect_timeout=10)
    return ActionSpec(
        action,
        argv,
        f"ssh -p {port} $SERVER {short_label}",
        clean_win_env(),
        port,
        [port],
        profile,
    )


class JobManager:
    """Runs background subprocess actions with ring-buffer logs and SSE subscribers."""

    def __init__(self) -> None:
        self._jobs: dict[str, _JobState] = {}
        self._order: deque[str] = deque()
        self._lock = threading.Lock()

    def start(self, spec: ActionSpec) -> dict[str, Any]:
        """Launch `spec` in a daemon thread and return its initial metadata snapshot."""
        job_id = uuid.uuid4().hex[:10]
        state = _JobState(
            meta=_JobMeta(
                job_id=job_id,
                action=spec.action,
                port=spec.port,
                ports=list(spec.ports),
                profile=spec.profile,
                display_command=spec.display_command,
            )
        )
        with self._lock:
            self._jobs[job_id] = state
            self._order.appendleft(job_id)
            while len(self._order) > MAX_JOBS:
                old_id = self._order.pop()
                old = self._jobs.get(old_id)
                if old and old.runtime.status != "running":
                    self._jobs.pop(old_id, None)
        thread = threading.Thread(target=self._run, args=(state, spec), daemon=True)
        thread.start()
        return state.snapshot()

    def _emit(self, state: _JobState, line: str) -> None:
        with state.io.lock:
            state.io.lines.append(line)
            for sub in list(state.io.subscribers):
                sub.put(("log", line))

    def _finish(self, state: _JobState, status: str, code: int | None) -> None:
        with state.io.lock:
            state.runtime.status = status
            state.runtime.exit_code = code
            state.runtime.ended_at = time.time()
            state.io.proc = None
            payload = json.dumps(state.snapshot())
            subs = list(state.io.subscribers)
            state.io.subscribers.clear()
        for sub in subs:
            sub.put(("done", payload))
            sub.put(None)

    def _run(self, state: _JobState, spec: ActionSpec) -> None:
        self._emit(state, f"$ {spec.display_command}")
        try:
            with subprocess.Popen(
                spec.argv,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=spec.env,
                cwd=WORKSPACE_ROOT,
                creationflags=_creation_flags(),
            ) as proc:
                with state.io.lock:
                    state.io.proc = proc
                if proc.stdout is not None:
                    for raw in proc.stdout:
                        self._emit(state, raw.rstrip("\r\n"))
                code = proc.wait()
        except OSError as exc:
            self._emit(state, f"ERROR: could not start command: {exc}")
            self._finish(state, "error", -1)
            return
        if state.runtime.stop_requested:
            self._emit(state, f"[stopped; exit {code}]")
            self._finish(state, "stopped", code)
        elif code == 0:
            self._finish(state, "done", 0)
        else:
            self._finish(state, "error", code)

    def list_jobs(self) -> list[dict[str, Any]]:
        """Return recent jobs, newest first."""
        with self._lock:
            ids = list(self._order)
            states = [self._jobs[jid] for jid in ids if jid in self._jobs]
        return [state.snapshot() for state in states]

    def get_job(self, job_id: str) -> _JobState | None:
        """Look up one job by id."""
        with self._lock:
            return self._jobs.get(job_id)

    def stop(self, job_id: str) -> dict[str, Any] | None:
        """Terminate a running job and its child process tree."""
        state = self.get_job(job_id)
        if state is None:
            return None
        with state.io.lock:
            proc = state.io.proc
            if proc is None or state.runtime.status != "running":
                return state.snapshot()
            state.runtime.stop_requested = True
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                capture_output=True,
                creationflags=_creation_flags(),
                check=False,
            )
        else:
            proc.terminate()
        return state.snapshot()

    def subscribe(
        self, job_id: str
    ) -> tuple[list[str], queue.Queue[tuple[str, str] | None], dict[str, Any]] | None:
        """Atomically snapshot existing output lines and register a live SSE queue."""
        state = self.get_job(job_id)
        if state is None:
            return None
        sub: queue.Queue[tuple[str, str] | None] = queue.Queue()
        with state.io.lock:
            history = list(state.io.lines)
            snap = state.snapshot()
            if state.runtime.status == "running":
                state.io.subscribers.append(sub)
        return history, sub, snap

    def unsubscribe(
        self, job_id: str, sub: queue.Queue[tuple[str, str] | None]
    ) -> None:
        """Remove a closed SSE subscriber queue."""
        state = self.get_job(job_id)
        if state is None:
            return
        with state.io.lock:
            if sub in state.io.subscribers:
                state.io.subscribers.remove(sub)


MOONCAKE_RESTART_WARNING = (
    "Mooncake d20261111 (#2930): if an existing Decode node restarts, "
    "restart the Prefill node too."
)

REMOTE_PD_ROUTER_APPLY_SCRIPT = r"""
import json, subprocess, sys, time, urllib.request

decode_urls = json.loads(sys.argv[1])
cmd = (
    "cd /root/deepseek-w8a8 && ./pd-router.sh stop && "
    f'DECODE_URLS="{" ".join(decode_urls)}" ./pd-router.sh start'
)
proc = subprocess.run(
    ["bash", "-lc", cmd],
    capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=45,
)
output = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
if proc.returncode != 0:
    print(json.dumps({"ok": False, "error": output or f"pd-router exited {proc.returncode}"}))
    raise SystemExit(0)

opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
healthy = False
for _ in range(15):
    try:
        with opener.open("http://127.0.0.1:8000/health", timeout=2) as resp:
            if resp.status == 200:
                healthy = True
                break
    except Exception:
        pass
    time.sleep(1)

status_proc = subprocess.run(
    ["bash", "-lc", "cd /root/deepseek-w8a8 && ./pd-router.sh status"],
    capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10,
)
print(json.dumps({
    "ok": healthy,
    "healthy": healthy,
    "output": output,
    "status": ((status_proc.stdout or "") + "\n" + (status_proc.stderr or "")).strip(),
    "error": None if healthy else "pd-router started but /health did not return HTTP 200 within 15s",
}))
"""


def decode_policy_for(count: int) -> str:
    """Match pd-router.sh policy: power_of_two for >=2 decode workers, else round_robin."""
    return "power_of_two" if count >= 2 else "round_robin"


def build_pd_router_apply_command(decode_urls: list[str]) -> str:
    """Build the shell command that restarts pd-router with the given decode URLs."""
    if not decode_urls:
        raise ValueError("At least one decode URL is required")
    quoted = " ".join(decode_urls)
    return (
        f"cd {REMOTE_BASE} && ./pd-router.sh stop && "
        f'DECODE_URLS="{quoted}" ./pd-router.sh start'
    )


def _validate_pd_router_ports(
    prefill_port: Any, decode_ports: Any
) -> tuple[int, list[int]]:
    p_port = validate_port(prefill_port)
    if not isinstance(decode_ports, list) or not decode_ports:
        raise ValueError("decodePorts must be a non-empty list of ports")
    d_ports: list[int] = []
    seen: set[int] = set()
    for raw in decode_ports:
        port = validate_port(raw)
        if port == p_port:
            raise ValueError(f"Prefill port {p_port} cannot also be a decode port")
        if port in seen:
            raise ValueError(f"Duplicate decode port: {port}")
        seen.add(port)
        d_ports.append(port)
    return p_port, d_ports


def apply_pd_router(
    cfg: ServerConfig,
    prefill_port: Any,
    decode_ports: Any,
    *,
    status_fn: Any = None,
    ssh_fn: Any = None,
) -> dict[str, Any]:
    """Resolve live eth0 IPs, validate roles, restart pd-router on Prefill, check /health."""
    p_port, d_ports = _validate_pd_router_ports(prefill_port, decode_ports)
    fetch_status = status_fn or fetch_node_status
    run_ssh = ssh_fn or _run_ssh_python

    p_status = fetch_status(cfg, p_port)
    if not p_status.get("reachable"):
        raise ValueError(f"Prefill node {p_port} is unreachable: {p_status.get('error')}")
    if p_status.get("pd_role") != "prefill":
        raise ValueError(
            f"Node {p_port} is not running pd-prefill (detected role: {p_status.get('pd_role')})"
        )
    router_info = p_status.get("pd_router") or {}
    if router_info and router_info.get("smg_staged") is False:
        raise ValueError(
            f"smg is not staged on prefill node {p_port}; copy .smg-site.tar and "
            ".smg-runtime-libs.tar to /root/deepseek-w8a8/ and run ./stage-smg.sh"
        )

    decode_urls: list[str] = []
    seen_ips: set[str] = set()
    for d_port in d_ports:
        d_status = fetch_status(cfg, d_port)
        if not d_status.get("reachable"):
            raise ValueError(f"Decode node {d_port} is unreachable: {d_status.get('error')}")
        if d_status.get("pd_role") != "decode":
            raise ValueError(
                f"Node {d_port} is not running pd-decode (detected role: {d_status.get('pd_role')})"
            )
        ip = str(d_status.get("eth0_ip") or "").strip()
        if not ip:
            raise ValueError(f"Decode node {d_port} has no eth0 IPv4 address")
        if ip in seen_ips:
            raise ValueError(f"Duplicate decode eth0 IP: {ip}")
        seen_ips.add(ip)
        decode_urls.append(f"http://{ip}:8000")

    policy = decode_policy_for(len(decode_urls))
    res = run_ssh(
        cfg,
        p_port,
        REMOTE_PD_ROUTER_APPLY_SCRIPT,
        args=[json.dumps(decode_urls)],
        timeout=70,
    )
    if not res.get("ok"):
        raise ValueError(str(res.get("error") or "Failed to apply pd-router"))

    return {
        "ok": True,
        "prefill_port": p_port,
        "decode_ports": d_ports,
        "decode_urls": decode_urls,
        "decode_policy": policy,
        "healthy": bool(res.get("healthy")),
        "status": res.get("status") or "",
        "warning": MOONCAKE_RESTART_WARNING,
    }


REMOTE_STOP_RAM_KEEPER_SCRIPT = r"""
import json, os, re, signal, sys, time
from pathlib import Path

pid = int(sys.argv[1])
cmdline_path = Path(f"/proc/{pid}/cmdline")
if not cmdline_path.is_file():
    print(json.dumps({"ok": False, "error": f"PID {pid} is not running"}))
    raise SystemExit(0)
try:
    raw = cmdline_path.read_bytes()
except OSError as exc:
    print(json.dumps({"ok": False, "error": f"Cannot inspect PID {pid}: {exc}"}))
    raise SystemExit(0)
parts = [p.decode("utf-8", "replace") for p in raw.split(b"\x00") if p]
idx = next((i for i, p in enumerate(parts) if p.endswith("ram_stage.py")), None)
if idx is None:
    print(json.dumps({"ok": False, "error": f"Refusing to stop PID {pid}: not a ram_stage.py keeper"}))
    raise SystemExit(0)
raw_path = parts[idx + 1] if idx + 1 < len(parts) else ""
name = Path(raw_path).name if raw_path else f"pid-{pid}"
if name.startswith("model-ram-"):
    name = name[len("model-ram-"):]
name = re.sub(r"-\d{8}-\d{6}$", "", name)
try:
    os.kill(pid, signal.SIGTERM)
except ProcessLookupError:
    print(json.dumps({"ok": True, "pid": pid, "name": name, "path": raw_path, "stopped": True}))
    raise SystemExit(0)
except OSError as exc:
    print(json.dumps({"ok": False, "error": f"Failed to signal PID {pid}: {exc}"}))
    raise SystemExit(0)

stopped = False
for _ in range(25):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        stopped = True
        break
    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.is_file():
        try:
            if " Z " in stat_path.read_text(encoding="utf-8", errors="replace"):
                stopped = True
                break
        except OSError:
            pass
    time.sleep(0.2)

print(json.dumps({
    "ok": stopped,
    "pid": pid,
    "name": name,
    "path": raw_path,
    "stopped": stopped,
    "error": None if stopped else f"Keeper PID {pid} did not exit within 5s after SIGTERM",
}))
"""


def validate_pid(raw_pid: Any) -> int:
    """Validate a positive integer PID (rejecting booleans and non-digits)."""
    if isinstance(raw_pid, bool):
        raise ValueError("pid must be a positive integer")
    if isinstance(raw_pid, int):
        pid = raw_pid
    elif isinstance(raw_pid, str) and raw_pid.strip().isascii() and raw_pid.strip().isdigit():
        pid = int(raw_pid.strip())
    else:
        raise ValueError("pid must be a positive integer")
    if pid < 1:
        raise ValueError("pid must be a positive integer")
    return pid


def stop_ram_keeper(
    cfg: ServerConfig,
    port: Any,
    raw_pid: Any,
    *,
    ssh_fn: Any = None,
) -> dict[str, Any]:
    """Stop one verified `ram_stage.py` keeper PID on a node via SIGTERM."""
    node_port = validate_port(port)
    pid = validate_pid(raw_pid)
    run_ssh = ssh_fn or _run_ssh_python
    res = run_ssh(
        cfg,
        node_port,
        REMOTE_STOP_RAM_KEEPER_SCRIPT,
        args=[str(pid)],
        timeout=20,
    )
    if not res.get("ok"):
        raise ValueError(str(res.get("error") or f"Failed to stop keeper PID {pid}"))
    return {
        "ok": True,
        "port": node_port,
        "pid": int(res.get("pid", pid)),
        "name": res.get("name") or "",
        "path": res.get("path") or "",
        "stopped": bool(res.get("stopped", True)),
    }
