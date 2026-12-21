"""Unit tests for the local MetaX C550 control-plane backend and HTTP server."""

from __future__ import annotations

import contextlib
import gzip
import http.client
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from dataclasses import dataclass
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest import mock

import ops
import server

TEST_SERVER = "node-1.example.invalid"
TEST_STORE = "/mnt/store/models"
TEST_PROFILE = "sample-model"


def _write_env(path: Path, text: str) -> Path:
    path.write_bytes(text.encode("utf-8"))
    return path


def _wait_for_terminal(
    manager: ops.JobManager, job_id: str, timeout: float = 5.0
) -> str:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = manager.get_job(job_id)
        if state is not None and state.runtime.status != "running":
            return state.runtime.status
        time.sleep(0.02)
    raise AssertionError(f"Job {job_id} did not finish within {timeout}s")


def _parse_sse(raw: bytes) -> list[tuple[str, str]]:
    events: list[tuple[str, str]] = []
    event = ""
    data_lines: list[str] = []
    for line in raw.decode("utf-8").splitlines():
        if line.startswith("event:"):
            event = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            data_lines.append(line.split(":", 1)[1].strip())
        elif not line and event:
            events.append((event, "\n".join(data_lines)))
            event = ""
            data_lines = []
    return events


@dataclass
class _HttpFixture:
    """Bundled paths and runtime objects for `HttpServerTests`."""

    dist_dir: Path
    panel_dir: Path
    large_js: str
    jobs: ops.JobManager
    httpd: ThreadingHTTPServer
    port: int


class ConfigAndValidationTests(unittest.TestCase):
    """Tests for server.env parsing, input validators and env cleanup."""

    def test_load_server_config_parses_supported_keys(self) -> None:
        """Read supported keys with export prefix and quotes; ignore others."""
        with tempfile.TemporaryDirectory() as tmp:
            env_file = _write_env(
                Path(tmp) / "server.env",
                "\n".join(
                    [
                        "# comment line",
                        f"export SERVER='{TEST_SERVER}'",
                        f'MODEL_STORE="{TEST_STORE}"',
                        f"DEFAULT_MODEL={TEST_PROFILE}",
                        "IGNORED_KEY=should-not-appear",
                    ]
                )
                + "\n",
            )
            cfg = ops.load_server_config(env_file)
        self.assertEqual(cfg.server, TEST_SERVER)
        self.assertEqual(cfg.model_store, TEST_STORE)
        self.assertEqual(cfg.default_model, TEST_PROFILE)

    def test_load_server_config_missing_file_returns_empty(self) -> None:
        """Return empty strings when server.env is absent."""
        with tempfile.TemporaryDirectory() as tmp:
            cfg = ops.load_server_config(Path(tmp) / "missing.env")
        self.assertEqual(cfg, ops.ServerConfig("", "", ""))

    def test_validate_port_accepts_and_rejects_edge_cases(self) -> None:
        """Accept integer/string ports in 1..65535 and reject invalid values."""
        self.assertEqual(ops.validate_port(20001), 20001)
        self.assertEqual(ops.validate_port(" 20002 "), 20002)
        for bad in (True, False, 0, 65536, -1, "abc", "", "20a01"):
            with self.assertRaises(ValueError):
                ops.validate_port(bad)

    def test_validate_ports_deduplicates_and_preserves_order(self) -> None:
        """Accept comma-separated strings or lists and deduplicate in order."""
        self.assertEqual(ops.validate_ports("20002, 20001,20002"), [20002, 20001])
        self.assertEqual(ops.validate_ports([20003, "20001", 20003]), [20003, 20001])
        invalid_ports: tuple[object, ...] = ("", " , ", [], 20001)
        for bad in invalid_ports:
            with self.assertRaises(ValueError):
                ops.validate_ports(bad)

    def test_validate_profile_checks_pattern_and_allowlist(self) -> None:
        """Allow known clean profile names and reject unknown or unsafe names."""
        allowed = [TEST_PROFILE, "other-model"]
        self.assertEqual(
            ops.validate_profile(f" {TEST_PROFILE} ", allowed), TEST_PROFILE
        )
        for bad in (123, "", "../escape", "bad/name", "unknown-model"):
            with self.assertRaises(ValueError):
                ops.validate_profile(bad, allowed)

    def test_validate_label_normalizes_and_limits_length(self) -> None:
        """Default blank labels to node-<port> and enforce 64-character max."""
        self.assertEqual(ops.validate_label(None, 20001), "node-20001")
        self.assertEqual(ops.validate_label("   ", 20001), "node-20001")
        self.assertEqual(ops.validate_label("  gpu   rack A  ", 20001), "gpu rack A")
        with self.assertRaises(ValueError):
            ops.validate_label("x" * 65, 20001)

    def test_clean_win_env_strips_unix_agent_socket_only(self) -> None:
        """Strip Unix-socket SSH_AUTH_SOCK while keeping Windows named pipes."""
        with mock.patch.dict(os.environ, {"SSH_AUTH_SOCK": "/tmp/agent.sock"}):
            self.assertNotIn("SSH_AUTH_SOCK", ops.clean_win_env())
        pipe = r"\\.\pipe\openssh-ssh-agent"
        with mock.patch.dict(os.environ, {"SSH_AUTH_SOCK": pipe}):
            self.assertEqual(ops.clean_win_env()["SSH_AUTH_SOCK"], pipe)


class NodeStoreTests(unittest.TestCase):
    """Tests for fleet node CRUD and atomic JSON persistence."""

    def test_crud_and_atomic_replace(self) -> None:
        """Support add, update, delete and leave no temporary file behind."""
        with tempfile.TemporaryDirectory() as tmp:
            nodes_file = Path(tmp) / "panel-nodes.json"
            self.assertEqual(ops.load_nodes(nodes_file), [])
            after_add = ops.upsert_node(20001, "alpha", nodes_file)
            self.assertEqual(after_add, [{"port": 20001, "label": "alpha"}])
            after_second = ops.upsert_node(20002, "beta", nodes_file)
            self.assertEqual(len(after_second), 2)
            after_update = ops.upsert_node(20001, "alpha-2", nodes_file)
            self.assertEqual(after_update[0]["label"], "alpha-2")
            after_delete = ops.delete_node(20002, nodes_file)
            self.assertEqual(after_delete, [{"port": 20001, "label": "alpha-2"}])
            self.assertFalse(nodes_file.with_suffix(".tmp").exists())
            reloaded = ops.load_nodes(nodes_file)
            self.assertEqual(reloaded, after_delete)

    def test_load_nodes_skips_corrupt_or_invalid_entries(self) -> None:
        """Handle corrupt JSON, non-list JSON and malformed node records."""
        with tempfile.TemporaryDirectory() as tmp:
            nodes_file = Path(tmp) / "nodes.json"
            nodes_file.write_text("{broken", encoding="utf-8")
            self.assertEqual(ops.load_nodes(nodes_file), [])
            nodes_file.write_text('{"port": 20001}', encoding="utf-8")
            self.assertEqual(ops.load_nodes(nodes_file), [])
            payload = [
                "not-a-dict",
                {"label": "missing-port"},
                {"port": 99999, "label": "bad-port"},
                {"port": 20001, "label": "good"},
            ]
            nodes_file.write_text(json.dumps(payload), encoding="utf-8")
            self.assertEqual(
                ops.load_nodes(nodes_file), [{"port": 20001, "label": "good"}]
            )


class ActionSpecTests(unittest.TestCase):
    """Tests for `build_action_spec` across key single- and multi-port actions."""

    def setUp(self) -> None:
        self._stack = contextlib.ExitStack()
        tmp_dir = self._stack.enter_context(tempfile.TemporaryDirectory())
        self.models_dir = Path(tmp_dir) / "models"
        self.models_dir.mkdir()
        self.cfg = ops.ServerConfig(
            server=TEST_SERVER,
            model_store=TEST_STORE,
            default_model=TEST_PROFILE,
        )
        self._stack.enter_context(mock.patch.object(ops, "MODELS_DIR", self.models_dir))

    def tearDown(self) -> None:
        self._stack.close()

    def test_rejects_missing_server_and_unknown_action(self) -> None:
        """Reject unconfigured SERVER and unsupported action names."""
        empty_cfg = ops.ServerConfig("", "", "")
        with self.assertRaises(ValueError):
            ops.build_action_spec(empty_cfg, ops.ActionRequest("status", port=20001))
        with self.assertRaises(ValueError):
            ops.build_action_spec(self.cfg, ops.ActionRequest("bogus", port=20001))

    def test_push_env_requires_lf_endings(self) -> None:
        """Allow LF-encoded profile env files and reject CRLF line endings."""
        env_path = self.models_dir / f"{TEST_PROFILE}.env"
        env_path.write_bytes(b"MODEL=demo\n")
        spec = ops.build_action_spec(
            self.cfg, ops.ActionRequest("push_env", port=20001, profile=TEST_PROFILE)
        )
        self.assertEqual(spec.action, "push_env")
        self.assertEqual(spec.port, 20001)
        self.assertEqual(spec.argv[0], ops.SCP_EXE)
        remote_target = f"{TEST_SERVER}:{ops.REMOTE_BASE}/models/{TEST_PROFILE}.env"
        self.assertIn(remote_target, spec.argv)

        env_path.write_bytes(b"MODEL=demo\r\n")
        with self.assertRaises(ValueError):
            ops.build_action_spec(
                self.cfg,
                ops.ActionRequest("push_env", port=20001, profile=TEST_PROFILE),
            )

    def test_deploy_and_bootstrap_and_remote_actions(self) -> None:
        """Build expected argv and display commands for deploy, restart and status."""
        (self.models_dir / f"{TEST_PROFILE}.env").write_bytes(b"MODEL=demo\n")
        deploy = ops.build_action_spec(
            self.cfg,
            ops.ActionRequest(
                "deploy", port=20001, profile=TEST_PROFILE, no_embed=True
            ),
        )
        self.assertIn("--no-embed", deploy.display_command)
        self.assertEqual(deploy.argv[0], ops.BASH_EXE)
        self.assertIn(f"PORT=20001 PROFILE={TEST_PROFILE}", deploy.argv[2])

        boot = ops.build_action_spec(
            self.cfg, ops.ActionRequest("bootstrap", port=20002, profile=TEST_PROFILE)
        )
        self.assertIn(
            f"PORT=20002 PROFILE={TEST_PROFILE} bash serve/c550/bootstrap.sh --update",
            boot.display_command,
        )
        self.assertIn(f"PORT=20002 PROFILE={TEST_PROFILE}", boot.argv[2])
        self.assertEqual(boot.profile, TEST_PROFILE)

        restart = ops.build_action_spec(
            self.cfg, ops.ActionRequest("restart", port=20001, profile=TEST_PROFILE)
        )
        self.assertEqual(restart.argv[0], ops.SSH_EXE)
        self.assertIn(f"dsctl.sh start {TEST_PROFILE}", restart.argv[-1])

        status = ops.build_action_spec(
            self.cfg, ops.ActionRequest("status", port=20001)
        )
        self.assertIsNone(status.profile)
        self.assertIn("dsctl.sh status", status.argv[-1])

        abort_no_prof = ops.build_action_spec(
            self.cfg, ops.ActionRequest("abort_all", port=20001)
        )
        self.assertIsNone(abort_no_prof.profile)
        self.assertEqual(abort_no_prof.argv[0], ops.SSH_EXE)
        self.assertIn("/abort_request", abort_no_prof.argv[-1])
        self.assertIn("abort_all", abort_no_prof.display_command)

        abort_prof = ops.build_action_spec(
            self.cfg, ops.ActionRequest("abort_all", port=20001, profile=TEST_PROFILE)
        )
        self.assertEqual(abort_prof.profile, TEST_PROFILE)
        self.assertIn(TEST_PROFILE, abort_prof.display_command)
        self.assertIn(TEST_PROFILE, abort_prof.argv[-1])

    def test_pull_logs_dry_and_apply(self) -> None:
        """Construct multi-port pull-server-logs dry-run and apply commands."""
        dry = ops.build_action_spec(
            self.cfg, ops.ActionRequest("pull_logs_dry", ports=[20001, 20002])
        )
        self.assertIsNone(dry.port)
        self.assertEqual(dry.ports, [20001, 20002])
        self.assertNotIn("--apply", dry.display_command)
        self.assertIn("pull-server-logs.sh 20001 20002", dry.argv[2])

        apply_spec = ops.build_action_spec(
            self.cfg, ops.ActionRequest("pull_logs_apply", ports=[20002, 20001])
        )
        self.assertIn("--apply 20002 20001", apply_spec.display_command)
        self.assertIn("unset SSH_AUTH_SOCK", apply_spec.argv[2])


class JobManagerTests(unittest.TestCase):
    """Tests for background subprocess lifecycle, buffering and cancellation."""

    def _spec(self, code: str, action: str = "test") -> ops.ActionSpec:
        return ops.ActionSpec(
            action=action,
            argv=[sys.executable, "-c", code],
            display_command=f"python -c {action}",
            env=dict(os.environ),
            port=20001,
            ports=[20001],
            profile=TEST_PROFILE,
        )

    def test_success_and_error_jobs(self) -> None:
        """Capture output lines, exit codes and newest-first job ordering."""
        manager = ops.JobManager()
        ok = manager.start(self._spec("print('alpha'); print('beta')", "ok"))
        self.assertEqual(_wait_for_terminal(manager, ok["job_id"]), "done")
        sub = manager.subscribe(ok["job_id"])
        self.assertIsNotNone(sub)
        assert sub is not None
        history, sub_q, snap = sub
        self.assertEqual(snap["exit_code"], 0)
        self.assertIn("alpha", history)
        self.assertIn("beta", history)
        manager.unsubscribe(ok["job_id"], sub_q)

        fail = manager.start(
            self._spec("import sys; print('boom'); sys.exit(3)", "fail")
        )
        self.assertEqual(_wait_for_terminal(manager, fail["job_id"]), "error")
        jobs = manager.list_jobs()
        self.assertEqual(jobs[0]["job_id"], fail["job_id"])
        self.assertEqual(jobs[0]["exit_code"], 3)

    def test_stop_running_job_and_missing_jobs(self) -> None:
        """Terminate an active subprocess job and return None for unknown ids."""
        manager = ops.JobManager()
        self.assertIsNone(manager.stop("missing"))
        self.assertIsNone(manager.subscribe("missing"))

        job = manager.start(self._spec("import time; time.sleep(30)", "slow"))
        job_id = job["job_id"]
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            state = manager.get_job(job_id)
            if state is not None and state.io.proc is not None:
                break
            time.sleep(0.02)
        self.assertIsNotNone(manager.stop(job_id))
        self.assertEqual(_wait_for_terminal(manager, job_id), "stopped")


class HttpServerTests(unittest.TestCase):
    """Integration tests against `PanelHandler` bound to ephemeral port 0."""

    def setUp(self) -> None:
        self._stack = contextlib.ExitStack()
        root = Path(self._stack.enter_context(tempfile.TemporaryDirectory()))
        nodes_path = root / "nodes.json"
        models_dir = root / "models"
        models_dir.mkdir()
        (models_dir / f"{TEST_PROFILE}.env").write_bytes(b"MODEL=demo\n")
        env_path = _write_env(
            root / "server.env",
            f"SERVER={TEST_SERVER}\nMODEL_STORE={TEST_STORE}\n"
            f"DEFAULT_MODEL={TEST_PROFILE}\n",
        )
        dist_dir = root / "dist"
        assets_dir = dist_dir / "assets"
        assets_dir.mkdir(parents=True)
        panel_dir = root / "panel"
        panel_dir.mkdir()
        (root / "secret.txt").write_bytes(b"top-secret")
        (dist_dir / "index.html").write_bytes(
            b"<!doctype html><html><body>SPA-OK</body></html>"
        )
        large_js = "console.log('panel');\n" * 120
        (assets_dir / "app.js").write_bytes(large_js.encode("utf-8"))
        (assets_dir / "tiny.css").write_bytes(b"body{}")

        jobs = ops.JobManager()
        for target, name, value in (
            (ops, "NODES_PATH", nodes_path),
            (ops, "SERVER_ENV_PATH", env_path),
            (ops, "MODELS_DIR", models_dir),
            (server, "WEB_DIST_DIR", dist_dir),
            (server, "PANEL_DIR", panel_dir),
            (server, "JOBS", jobs),
        ):
            self._stack.enter_context(mock.patch.object(target, name, value))

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.PanelHandler)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        self._stack.callback(thread.join, 3)
        self._stack.callback(httpd.server_close)
        self._stack.callback(httpd.shutdown)
        self._fx = _HttpFixture(
            dist_dir=dist_dir,
            panel_dir=panel_dir,
            large_js=large_js,
            jobs=jobs,
            httpd=httpd,
            port=httpd.server_port,
        )

    def tearDown(self) -> None:
        self._stack.close()

    def _request(
        self,
        method: str,
        path: str,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        conn = http.client.HTTPConnection("127.0.0.1", self._fx.port, timeout=5)
        try:
            req_headers = dict(headers or {})
            conn.putrequest(
                method,
                path,
                skip_host="Host" in req_headers,
                skip_accept_encoding="Accept-Encoding" in req_headers,
            )
            for key, value in req_headers.items():
                conn.putheader(key, value)
            if body is not None:
                conn.putheader("Content-Length", str(len(body)))
            conn.endheaders(body)
            resp = conn.getresponse()
            raw = resp.read()
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            return resp.status, resp_headers, raw
        finally:
            conn.close()

    def test_config_and_nodes_crud_endpoints(self) -> None:
        """Serve /api/config and /api/nodes CRUD endpoints with JSON payloads."""
        status, _, raw = self._request("GET", "/api/config")
        self.assertEqual(status, 200)
        self.assertEqual(
            json.loads(raw),
            {
                "profiles": [TEST_PROFILE],
                "default_model": TEST_PROFILE,
                "server_configured": True,
            },
        )
        status, _, raw = self._request("GET", "/api/nodes")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw), {"nodes": []})

        payload = json.dumps({"port": 20001, "label": "node-a"}).encode("utf-8")
        status, _, raw = self._request(
            "POST",
            "/api/nodes",
            body=payload,
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(status, 201)
        self.assertEqual(json.loads(raw)["nodes"], [{"port": 20001, "label": "node-a"}])

        status, _, raw = self._request("DELETE", "/api/nodes/20001")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw)["nodes"], [])

        status, _, _ = self._request("GET", "/api/does-not-exist")
        self.assertEqual(status, 404)

    def test_host_origin_and_fetch_site_security(self) -> None:
        """Enforce loopback Host, HTTP loopback Origin and Sec-Fetch-Site checks."""
        port = self._fx.port
        for host in (
            f"127.0.0.1:{port}",
            f"localhost:{port}",
            "127.0.0.1",
            "localhost",
        ):
            status, _, _ = self._request("GET", "/api/config", headers={"Host": host})
            self.assertEqual(status, 200, host)

        for bad_host in (f"evil.example:{port}", "127.0.0.1:9999"):
            status, _, _ = self._request(
                "GET", "/api/config", headers={"Host": bad_host}
            )
            self.assertEqual(status, 403, bad_host)

        body = json.dumps({"port": 20001, "label": "ok"}).encode("utf-8")
        for good_origin in (f"http://127.0.0.1:{port}", "http://localhost:5173"):
            status, _, _ = self._request(
                "POST",
                "/api/nodes",
                body=body,
                headers={"Origin": good_origin, "Sec-Fetch-Site": "same-origin"},
            )
            self.assertEqual(status, 201, good_origin)

        for bad_origin in (
            f"https://127.0.0.1:{port}",
            "http://evil.example",
            "null",
            "http://127.0.0.1:notaport",
        ):
            status, _, _ = self._request(
                "POST", "/api/nodes", body=body, headers={"Origin": bad_origin}
            )
            self.assertEqual(status, 403, bad_origin)

        status, _, _ = self._request(
            "DELETE",
            "/api/nodes/20001",
            headers={"Sec-Fetch-Site": "cross-site"},
        )
        self.assertEqual(status, 403)

        status, _, _ = self._request(
            "PUT", "/api/nodes", headers={"Origin": "http://evil.example"}
        )
        self.assertEqual(status, 403)
        status, _, _ = self._request("PATCH", "/api/nodes")
        self.assertEqual(status, 405)

    def test_spa_serving_cache_headers_traversal_and_gzip(self) -> None:
        """Serve Vite dist assets, SPA fallback, gzip responses and block traversal."""
        status, headers, raw = self._request("GET", "/")
        self.assertEqual(status, 200)
        self.assertEqual(headers["cache-control"], "no-cache")
        self.assertEqual(headers["x-content-type-options"], "nosniff")
        self.assertIn(b"SPA-OK", raw)

        status, headers, raw = self._request("GET", "/nodes/20001")
        self.assertEqual(status, 200)
        self.assertIn(b"SPA-OK", raw)
        self.assertEqual(headers["cache-control"], "no-cache")

        status, headers, raw = self._request(
            "GET", "/assets/app.js", headers={"Accept-Encoding": "gzip"}
        )
        self.assertEqual(status, 200)
        self.assertEqual(
            headers["cache-control"], "public, max-age=31536000, immutable"
        )
        self.assertEqual(headers["content-encoding"], "gzip")
        self.assertEqual(headers["vary"], "Accept-Encoding")
        self.assertIn("text/javascript", headers["content-type"])
        self.assertEqual(gzip.decompress(raw).decode("utf-8"), self._fx.large_js)

        status, headers, raw = self._request(
            "GET", "/assets/app.js", headers={"Accept-Encoding": "gzip;q=0"}
        )
        self.assertEqual(status, 200)
        self.assertNotIn("content-encoding", headers)
        self.assertEqual(raw.decode("utf-8"), self._fx.large_js)

        status, headers, _ = self._request(
            "GET", "/assets/tiny.css", headers={"Accept-Encoding": "gzip"}
        )
        self.assertEqual(status, 200)
        self.assertNotIn("content-encoding", headers)

        status, _, _ = self._request("GET", "/assets/missing.js")
        self.assertEqual(status, 404)

        for bad_path in (
            "/../secret.txt",
            "/%2e%2e/secret.txt",
            "/assets/../../secret.txt",
        ):
            status, _, raw = self._request("GET", bad_path)
            self.assertEqual(status, 403, bad_path)
            self.assertNotIn(b"top-secret", raw)

    def test_unbuilt_ui_returns_503_and_legacy_fallback_works(self) -> None:
        """Return 503 when no UI exists and fall back to legacy index.html."""
        (self._fx.dist_dir / "index.html").unlink()
        status, headers, raw = self._request("GET", "/")
        self.assertEqual(status, 503)
        self.assertIn("text/plain", headers["content-type"])
        self.assertIn(b"launch.ps1", raw)
        self.assertIn(b"bun --cwd tools/panel/web run build", raw)

        status, _, _ = self._request("GET", "/api/config")
        self.assertEqual(status, 200)

        (self._fx.panel_dir / "index.html").write_bytes(b"LEGACY-OK")
        status, _, raw = self._request("GET", "/")
        self.assertEqual(status, 200)
        self.assertEqual(raw, b"LEGACY-OK")

    def test_sse_stream_delivers_log_and_done_without_gzip(self) -> None:
        """Stream job logs and terminal event via uncompressed SSE."""
        spec = ops.ActionSpec(
            action="status",
            argv=[sys.executable, "-c", "print('hello-sse')"],
            display_command="python -c sse",
            env=dict(os.environ),
            port=20001,
            ports=[20001],
            profile=None,
        )
        job = self._fx.jobs.start(spec)
        status, headers, raw = self._request(
            "GET",
            f"/api/jobs/{job['job_id']}/stream",
            headers={"Accept-Encoding": "gzip"},
        )
        self.assertEqual(status, 200)
        self.assertIn("text/event-stream", headers["content-type"])
        self.assertNotIn("content-encoding", headers)
        events = _parse_sse(raw)
        event_names = [name for name, _ in events]
        self.assertIn("log", event_names)
        self.assertEqual(event_names[-1], "done")
        done_payload: dict[str, Any] = json.loads(events[-1][1])
        self.assertEqual(done_payload["status"], "done")
        self.assertTrue(
            any("hello-sse" in data for name, data in events if name == "log")
        )

        status, _, _ = self._request("GET", "/api/jobs/deadbeef00/stream")
        self.assertEqual(status, 404)


class PdRouterTests(unittest.TestCase):
    """Tests for PD router policy, validation, IP resolution and apply flow."""

    def test_decode_policy_and_command(self) -> None:
        self.assertEqual(ops.decode_policy_for(1), "round_robin")
        self.assertEqual(ops.decode_policy_for(2), "power_of_two")
        self.assertEqual(ops.decode_policy_for(3), "power_of_two")
        cmd = ops.build_pd_router_apply_command(
            ["http://172.20.14.92:8000", "http://172.20.14.93:8000"]
        )
        self.assertIn("./pd-router.sh stop", cmd)
        self.assertIn(
            'DECODE_URLS="http://172.20.14.92:8000 http://172.20.14.93:8000"', cmd
        )
        with self.assertRaises(ValueError):
            ops.build_pd_router_apply_command([])

    def test_apply_pd_router_1d_and_2d(self) -> None:
        cfg = ops.ServerConfig(server=TEST_SERVER, model_store=TEST_STORE, default_model="m")
        statuses = {
            30652: {
                "reachable": True,
                "pd_role": "prefill",
                "eth0_ip": "172.20.25.40",
                "pd_router": {"running": True, "healthy": True, "smg_staged": True},
            },
            32490: {"reachable": True, "pd_role": "decode", "eth0_ip": "172.20.14.92"},
            32491: {"reachable": True, "pd_role": "decode", "eth0_ip": "172.20.14.93"},
        }
        calls: list[list[str] | None] = []

        def fake_ssh(_cfg: Any, _port: int, _script: str, args: list[str] | None = None, timeout: int = 25) -> dict[str, Any]:
            calls.append(args)
            return {"ok": True, "healthy": True, "status": "pd-router running"}

        res1 = ops.apply_pd_router(
            cfg, 30652, [32490], status_fn=lambda _c, p: statuses[p], ssh_fn=fake_ssh
        )
        self.assertEqual(res1["decode_policy"], "round_robin")
        self.assertEqual(res1["decode_urls"], ["http://172.20.14.92:8000"])
        self.assertTrue(res1["healthy"])
        self.assertIn("2930", res1["warning"])

        res2 = ops.apply_pd_router(
            cfg,
            30652,
            [32490, 32491],
            status_fn=lambda _c, p: statuses[p],
            ssh_fn=fake_ssh,
        )
        self.assertEqual(res2["decode_policy"], "power_of_two")
        self.assertEqual(
            res2["decode_urls"],
            ["http://172.20.14.92:8000", "http://172.20.14.93:8000"],
        )
        self.assertEqual(len(calls), 2)

    def test_apply_pd_router_rejects_invalid_nodes(self) -> None:
        cfg = ops.ServerConfig(server=TEST_SERVER, model_store=TEST_STORE, default_model="m")
        statuses = {
            30652: {
                "reachable": True,
                "pd_role": "prefill",
                "eth0_ip": "172.20.25.40",
                "pd_router": {"running": False, "healthy": False, "smg_staged": True},
            },
            30653: {
                "reachable": True,
                "pd_role": "prefill",
                "eth0_ip": "172.20.25.41",
                "pd_router": {"running": False, "healthy": False, "smg_staged": False},
            },
            32490: {"reachable": True, "pd_role": "aggregated", "eth0_ip": "172.20.14.92"},
            32491: {"reachable": True, "pd_role": "decode", "eth0_ip": None},
            32492: {"reachable": False, "error": "timeout"},
        }
        with self.assertRaisesRegex(ValueError, "Duplicate decode port"):
            ops.apply_pd_router(cfg, 30652, [32490, 32490], status_fn=lambda _c, p: statuses[p])
        with self.assertRaisesRegex(ValueError, "not running pd-decode"):
            ops.apply_pd_router(cfg, 30652, [32490], status_fn=lambda _c, p: statuses[p])
        with self.assertRaisesRegex(ValueError, "no eth0 IPv4"):
            ops.apply_pd_router(cfg, 30652, [32491], status_fn=lambda _c, p: statuses[p])
        with self.assertRaisesRegex(ValueError, "unreachable"):
            ops.apply_pd_router(cfg, 30652, [32492], status_fn=lambda _c, p: statuses[p])
        with self.assertRaisesRegex(ValueError, "smg is not staged"):
            ops.apply_pd_router(cfg, 30653, [32490], status_fn=lambda _c, p: statuses[p])


class RamKeeperTests(unittest.TestCase):
    def test_validate_pid_rejects_invalid_values(self) -> None:
        self.assertEqual(ops.validate_pid(4321), 4321)
        self.assertEqual(ops.validate_pid(" 9001 "), 9001)
        for bad in (0, -1, True, False, "", "abc", None, 1.5):
            with self.assertRaises(ValueError):
                ops.validate_pid(bad)

    def test_stop_ram_keeper_success_and_rejection(self) -> None:
        cfg = ops.ServerConfig(server=TEST_SERVER, model_store=TEST_STORE, default_model="m")
        seen: list[tuple[int, list[str]]] = []

        def ok_ssh(_cfg: object, port: int, _script: str, *, args: list[str], timeout: int) -> dict[str, object]:
            self.assertEqual(timeout, 20)
            seen.append((port, args))
            return {
                "ok": True,
                "pid": int(args[0]),
                "name": "example-model-a",
                "path": "/root/model-ram-example-model-a",
                "stopped": True,
            }

        res = ops.stop_ram_keeper(cfg, 20001, 4321, ssh_fn=ok_ssh)
        self.assertTrue(res["ok"])
        self.assertEqual(res["port"], 20001)
        self.assertEqual(res["pid"], 4321)
        self.assertTrue(res["stopped"])
        self.assertEqual(seen, [(20001, ["4321"])])

        def refuse_ssh(_cfg: object, _port: int, _script: str, *, args: list[str], timeout: int) -> dict[str, object]:
            return {"ok": False, "error": f"Refusing to stop PID {args[0]}: not a ram_stage.py keeper"}

        with self.assertRaisesRegex(ValueError, "not a ram_stage.py keeper"):
            ops.stop_ram_keeper(cfg, 20001, 1234, ssh_fn=refuse_ssh)


if __name__ == "__main__":
    unittest.main()
