"""HTTP/SSE server for the local-only C550 fleet control plane.

Binds strictly to 127.0.0.1 using Python's standard library `ThreadingHTTPServer`.
"""

from __future__ import annotations

import argparse
import gzip
import json
import mimetypes
import queue
import re
import webbrowser
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import ops

PANEL_DIR = Path(__file__).resolve().parent
WEB_DIST_DIR = PANEL_DIR / "web" / "dist"
HOST = "127.0.0.1"
DEFAULT_PORT = 8787
MAX_BODY_BYTES = 65536
GZIP_MIN_BYTES = 1024
MUTATING_METHODS = frozenset({"POST", "DELETE", "PUT", "PATCH"})
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost"})
NODE_DELETE_RE = re.compile(r"^/api/nodes/(\d+)$")
NODE_KEEPER_STOP_RE = re.compile(r"^/api/nodes/(\d+)/ram-keepers/stop$")
JOB_STREAM_RE = re.compile(r"^/api/jobs/([a-f0-9]+)/stream$")
JOB_STOP_RE = re.compile(r"^/api/jobs/([a-f0-9]+)/stop$")

CACHE_NO_STORE = "no-store"
CACHE_NO_CACHE = "no-cache"
CACHE_IMMUTABLE = "public, max-age=31536000, immutable"
UNBUILT_UI_MESSAGE = (
    "Control plane UI is not built. "
    "Run .\\tools\\panel\\launch.ps1 or bun --cwd tools/panel/web run build.\n"
)

MIME_TYPES: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
    ".map": "application/json; charset=utf-8",
}

LEGACY_ASSETS: dict[str, tuple[str, str]] = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}

COMPRESSIBLE_TYPES = frozenset(
    {"application/javascript", "application/json", "image/svg+xml"}
)

JOBS = ops.JobManager()


def _is_allowed_host(hosts: list[str] | None, bound_port: int) -> bool:
    if not hosts or len(hosts) != 1:
        return False
    value = hosts[0].strip().lower()
    allowed = {
        "127.0.0.1",
        "localhost",
        f"127.0.0.1:{bound_port}",
        f"localhost:{bound_port}",
    }
    return value in allowed


def _is_allowed_origin(origins: list[str] | None) -> bool:
    if not origins:
        return True
    if len(origins) != 1:
        return False
    parsed = urlparse(origins[0].strip())
    valid_parts = (
        parsed.scheme == "http"
        and parsed.hostname in LOOPBACK_HOSTS
        and parsed.username is None
        and parsed.password is None
        and not (parsed.path or parsed.params or parsed.query or parsed.fragment)
    )
    if not valid_parts:
        return False
    try:
        port = parsed.port
    except ValueError:
        return False
    return port is None or 1 <= port <= 65535


def _is_allowed_fetch_site(values: list[str] | None) -> bool:
    if not values:
        return True
    return all(val.strip().lower() != "cross-site" for val in values)


def _content_type_for(file_path: Path) -> str:
    ext = file_path.suffix.lower()
    if ext in MIME_TYPES:
        return MIME_TYPES[ext]
    guessed, _ = mimetypes.guess_type(file_path.name)
    return guessed or "application/octet-stream"


def _is_compressible(content_type: str) -> bool:
    base_type = content_type.split(";", 1)[0].strip().lower()
    return base_type.startswith("text/") or base_type in COMPRESSIBLE_TYPES


def _accepts_gzip(header: str) -> bool:
    for part in header.split(","):
        segments = [seg.strip().lower() for seg in part.split(";")]
        if not segments or segments[0] != "gzip":
            continue
        for param in segments[1:]:
            if param.startswith("q="):
                try:
                    return float(param[2:]) > 0.0
                except ValueError:
                    return False
        return True
    return False


def _is_api_path(path: str) -> bool:
    return path == "/api" or path.startswith("/api/")


def _cache_control_for(candidate: Path, dist_root: Path) -> str:
    index_path = (dist_root / "index.html").resolve()
    assets_root = (dist_root / "assets").resolve()
    if candidate == index_path:
        return CACHE_NO_CACHE
    if candidate.is_relative_to(assets_root):
        return CACHE_IMMUTABLE
    return CACHE_NO_CACHE


def _resolve_dist_target(path: str, dist_root: Path) -> tuple[str, Path | None]:
    rel = unquote(path).lstrip("/")
    if "\x00" in rel or Path(rel).is_absolute():
        return ("forbidden", None)
    if not rel:
        return ("file", (dist_root / "index.html").resolve())
    candidate = (dist_root / rel).resolve()
    if not candidate.is_relative_to(dist_root):
        return ("forbidden", None)
    if candidate.is_file():
        return ("file", candidate)
    assets_root = (dist_root / "assets").resolve()
    if candidate.is_relative_to(assets_root):
        return ("not_found", None)
    return ("file", (dist_root / "index.html").resolve())


class PanelHandler(BaseHTTPRequestHandler):
    """REST, SPA static and SSE request handler for the local control plane."""

    protocol_version = "HTTP/1.1"

    def __getattr__(self, name: str) -> Callable[[], None]:
        handlers: dict[str, Callable[[], None]] = {
            "do_GET": self._handle_get,
            "do_POST": self._handle_post,
            "do_DELETE": self._handle_delete,
            "do_PUT": self._handle_method_not_allowed,
            "do_PATCH": self._handle_method_not_allowed,
        }
        handler = handlers.get(name)
        if handler is None:
            raise AttributeError(name)
        return handler

    def log_message(self, format: str, *args: object) -> None:
        """Keep console output quiet unless an error needs attention."""

    def _bound_port(self) -> int:
        if isinstance(self.server, ThreadingHTTPServer):
            return self.server.server_port
        return DEFAULT_PORT

    def _reject_forbidden(self, message: str) -> bool:
        self.close_connection = True
        self._send_error(message, HTTPStatus.FORBIDDEN)
        return False

    def parse_request(self) -> bool:
        """Enforce loopback Host, Origin and Sec-Fetch-Site checks on requests."""
        if not super().parse_request():
            return False
        if not _is_allowed_host(self.headers.get_all("Host"), self._bound_port()):
            return self._reject_forbidden("Forbidden Host header")
        if self.command in MUTATING_METHODS:
            if not _is_allowed_origin(self.headers.get_all("Origin")):
                return self._reject_forbidden("Forbidden Origin header")
            if not _is_allowed_fetch_site(self.headers.get_all("Sec-Fetch-Site")):
                return self._reject_forbidden("Forbidden cross-site request")
        return True

    def _send_bytes(
        self,
        status: HTTPStatus,
        content_type: str,
        body: bytes,
        cache_control: str = CACHE_NO_STORE,
    ) -> None:
        compressible = _is_compressible(content_type)
        accept_encoding = ",".join(self.headers.get_all("Accept-Encoding") or ())
        use_gzip = (
            compressible
            and len(body) >= GZIP_MIN_BYTES
            and _accepts_gzip(accept_encoding)
        )
        payload = gzip.compress(body) if use_gzip else body
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", cache_control)
        self.send_header("X-Content-Type-Options", "nosniff")
        if compressible:
            self.send_header("Vary", "Accept-Encoding")
        if use_gzip:
            self.send_header("Content-Encoding", "gzip")
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(payload)

    def _send_json(self, payload: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", body)

    def _send_error(
        self, message: str, status: HTTPStatus = HTTPStatus.BAD_REQUEST
    ) -> None:
        self._send_json({"error": message}, status=status)

    def _read_json(self) -> dict[str, Any]:
        length_raw = self.headers.get("Content-Length", "0")
        try:
            length = int(length_raw)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length") from exc
        if length < 0 or length > MAX_BODY_BYTES:
            raise ValueError("Request body size out of range")
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def _serve_dist(self, path: str, dist_root: Path) -> bool:
        if _is_api_path(path):
            return False
        status, target = _resolve_dist_target(path, dist_root)
        if status == "forbidden":
            self._send_error("Forbidden", HTTPStatus.FORBIDDEN)
            return True
        if status == "not_found" or target is None or not target.is_file():
            self._send_error("Not found", HTTPStatus.NOT_FOUND)
            return True
        self._send_bytes(
            HTTPStatus.OK,
            _content_type_for(target),
            target.read_bytes(),
            cache_control=_cache_control_for(target, dist_root),
        )
        return True

    def _serve_legacy(self, path: str) -> bool:
        asset = LEGACY_ASSETS.get(path)
        if asset is None:
            return False
        filename, content_type = asset
        file_path = PANEL_DIR / filename
        if not file_path.is_file():
            self._send_error(f"Missing asset: {filename}", HTTPStatus.NOT_FOUND)
            return True
        cache = CACHE_NO_CACHE if filename == "index.html" else CACHE_NO_STORE
        self._send_bytes(
            HTTPStatus.OK,
            content_type,
            file_path.read_bytes(),
            cache_control=cache,
        )
        return True

    def _serve_static(self, path: str) -> bool:
        if _is_api_path(path):
            return False
        dist_root = WEB_DIST_DIR.resolve()
        if (dist_root / "index.html").is_file():
            return self._serve_dist(path, dist_root)
        if (PANEL_DIR / "index.html").is_file():
            return self._serve_legacy(path)
        self._send_bytes(
            HTTPStatus.SERVICE_UNAVAILABLE,
            "text/plain; charset=utf-8",
            UNBUILT_UI_MESSAGE.encode("utf-8"),
        )
        return True

    def _handle_config(self) -> None:
        cfg = ops.load_server_config(ops.SERVER_ENV_PATH)
        self._send_json(
            {
                "profiles": ops.list_profiles(ops.MODELS_DIR),
                "default_model": cfg.default_model,
                "server_configured": bool(cfg.server),
            }
        )

    def _handle_status(self, query: dict[str, list[str]]) -> None:
        cfg = ops.load_server_config(ops.SERVER_ENV_PATH)
        if not cfg.server:
            self._send_error(
                "SERVER is not configured in server.env",
                HTTPStatus.SERVICE_UNAVAILABLE,
            )
            return
        raw_ports = query.get("ports", [""])[0].strip()
        if raw_ports:
            ports = ops.validate_ports(raw_ports)
        else:
            ports = [node["port"] for node in ops.load_nodes(ops.NODES_PATH)]
        self._send_json({"nodes": ops.fetch_fleet_status(cfg, ports)})

    def _handle_kv_spec(self, query: dict[str, list[str]]) -> None:
        cfg = ops.load_server_config(ops.SERVER_ENV_PATH)
        port = ops.validate_port(query.get("port", [""])[0])
        self._send_json(ops.fetch_kv_spec(cfg, port))

    def _handle_log_tail(self, query: dict[str, list[str]]) -> None:
        cfg = ops.load_server_config(ops.SERVER_ENV_PATH)
        port = ops.validate_port(query.get("port", [""])[0])
        raw_lines = query.get("lines", ["150"])[0].strip()
        lines = int(raw_lines) if raw_lines.isascii() and raw_lines.isdigit() else 150
        self._send_json(ops.fetch_log_tail(cfg, port, lines))

    def _write_sse(self, event: str, data: str) -> None:
        chunk = f"event: {event}\ndata: {data}\n\n".encode()
        self.wfile.write(chunk)
        self.wfile.flush()

    def _stream_job(self, job_id: str) -> None:
        subscribed = JOBS.subscribe(job_id)
        if subscribed is None:
            self._send_error("Job not found", HTTPStatus.NOT_FOUND)
            return
        history, sub, snap = subscribed
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", CACHE_NO_STORE)
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        self.close_connection = True
        try:
            for line in history:
                self._write_sse("log", json.dumps(line))
            if snap["status"] != "running":
                self._write_sse("done", json.dumps(snap))
                return
            self._pump_sse(sub)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass
        finally:
            JOBS.unsubscribe(job_id, sub)

    def _pump_sse(self, sub: queue.Queue[tuple[str, str] | None]) -> None:
        while True:
            try:
                item = sub.get(timeout=15)
            except queue.Empty:
                self.wfile.write(b": keepalive\n\n")
                self.wfile.flush()
                continue
            if item is None:
                break
            event, payload = item
            data = json.dumps(payload) if event == "log" else payload
            self._write_sse(event, data)
            if event == "done":
                break

    def _handle_start_action(self) -> None:
        cfg = ops.load_server_config(ops.SERVER_ENV_PATH)
        body = self._read_json()
        action = str(body.get("action", "")).strip()
        port = body.get("port")
        ports = body.get("ports")
        profile = body.get("profile")
        no_embed = bool(body.get("no_embed", False))
        req = ops.ActionRequest(
            action=action,
            port=port if port not in (None, "") else None,
            ports=ports if ports not in (None, "") else None,
            profile=str(profile) if profile not in (None, "") else None,
            no_embed=no_embed,
        )
        spec = ops.build_action_spec(cfg, req)
        job = JOBS.start(spec)
        self._send_json({**job, "job": job}, status=HTTPStatus.ACCEPTED)

    def _route_api_get(self, path: str, query: dict[str, list[str]]) -> bool:
        simple_routes: dict[str, Callable[[], None]] = {
            "/api/config": self._handle_config,
            "/api/nodes": lambda: self._send_json(
                {"nodes": ops.load_nodes(ops.NODES_PATH)}
            ),
            "/api/status": lambda: self._handle_status(query),
            "/api/kv-spec": lambda: self._handle_kv_spec(query),
            "/api/log-tail": lambda: self._handle_log_tail(query),
            "/api/jobs": lambda: self._send_json({"jobs": JOBS.list_jobs()}),
        }
        handler = simple_routes.get(path)
        if handler is not None:
            handler()
            return True
        if (match := JOB_STREAM_RE.match(path)) is not None:
            self._stream_job(match.group(1))
            return True
        return False

    def _handle_get(self) -> None:
        """Serve static UI assets, JSON read endpoints and SSE job streams."""
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)
        try:
            if self._serve_static(path):
                return
            if not self._route_api_get(path, query):
                self._send_error("Not found", HTTPStatus.NOT_FOUND)
        except ValueError as exc:
            self._send_error(str(exc), HTTPStatus.BAD_REQUEST)

    def _handle_post(self) -> None:
        """Handle node creation, job launch and job cancellation."""
        path = urlparse(self.path).path
        try:
            if path == "/api/nodes":
                body = self._read_json()
                port = ops.validate_port(body.get("port"))
                label = ops.validate_label(body.get("label"), port)
                nodes = ops.upsert_node(port, label, ops.NODES_PATH)
                self._send_json({"nodes": nodes}, status=HTTPStatus.CREATED)
            elif path == "/api/actions":
                self._handle_start_action()
            elif path == "/api/pd-router/apply":
                cfg = ops.load_server_config(ops.SERVER_ENV_PATH)
                body = self._read_json()
                result = ops.apply_pd_router(
                    cfg, body.get("prefillPort"), body.get("decodePorts")
                )
                self._send_json(result)
            elif (match := NODE_KEEPER_STOP_RE.match(path)) is not None:
                cfg = ops.load_server_config(ops.SERVER_ENV_PATH)
                body = self._read_json()
                result = ops.stop_ram_keeper(cfg, match.group(1), body.get("pid"))
                self._send_json(result)
            elif (match := JOB_STOP_RE.match(path)) is not None:
                job = JOBS.stop(match.group(1))
                if job is None:
                    self._send_error("Job not found", HTTPStatus.NOT_FOUND)
                else:
                    self._send_json({"job": job})
            else:
                self._send_error("Not found", HTTPStatus.NOT_FOUND)
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_error(str(exc), HTTPStatus.BAD_REQUEST)

    def _handle_delete(self) -> None:
        """Delete a registered node by SSH port."""
        path = urlparse(self.path).path
        match = NODE_DELETE_RE.match(path)
        if match is None:
            self._send_error("Not found", HTTPStatus.NOT_FOUND)
            return
        try:
            port = ops.validate_port(match.group(1))
        except ValueError as exc:
            self._send_error(str(exc), HTTPStatus.BAD_REQUEST)
            return
        self._send_json({"nodes": ops.delete_node(port, ops.NODES_PATH)})

    def _handle_method_not_allowed(self) -> None:
        self._send_error("Method not allowed", HTTPStatus.METHOD_NOT_ALLOWED)


def main() -> int:
    """Run the local-only HTTP server on 127.0.0.1."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args()
    port = ops.validate_port(args.port)
    http_server = ThreadingHTTPServer((HOST, port), PanelHandler)
    url = f"http://{HOST}:{port}/"
    print(f"C550 control plane listening on {url} (Ctrl-C to stop)", flush=True)
    if not args.no_open:
        webbrowser.open(url)
    try:
        http_server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        http_server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
