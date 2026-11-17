"""The qany daemon: a local HTTP server that keeps the models loaded.

It serves the search page (`qany gui`), answers the CLI when it asks for searches that
need a model, and re-indexes sources when their files change. Every answer comes from the
same functions the CLI calls; the reply names the CLI command that gives the same result.
"""

from __future__ import annotations

import json
import secrets
import shlex
import signal
import socketserver
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .. import client
from ..config import Config, load_config
from ..service import KINDS, Service, ServiceError

_PAGE = Path(__file__).with_name("index.html")
_TOKEN_HEADER = client.TOKEN_HEADER


def _first(params: dict, key: str) -> str:
    return params.get(key, [""])[0].strip()


def _reply(args: list[str], run) -> dict:
    """Run one operation and describe it the way the page and the CLI client expect."""
    started = time.perf_counter()
    data, error = None, None
    try:
        data = run()
    except (ServiceError, ValueError) as e:
        error = str(e)
    return {
        "command": shlex.join(["qany"] + args),
        "exit_code": 0 if error is None else 1,
        "elapsed_ms": round((time.perf_counter() - started) * 1000),
        "data": data,
        "error": error,
    }


class Handler(BaseHTTPRequestHandler):
    server: "GuiServer"

    def log_message(self, format, *args):  # noqa: A002  (silence per-request logging)
        pass

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        try:
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            # The page cancels a search when the query changes; nobody is waiting for this reply.
            self.close_connection = True

    def _json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def _allowed(self) -> bool:
        # The Host check stops DNS rebinding; the token stops other sites from calling the API.
        host = self.headers.get("Host", "")
        if host not in self.server.allowed_hosts:
            self._json({"error": "forbidden host"}, 403)
            return False
        if self.path.startswith("/api/") and not secrets.compare_digest(
            self.headers.get(_TOKEN_HEADER, ""), self.server.token
        ):
            self._json({"error": "missing or wrong token"}, 403)
            return False
        return True

    def do_GET(self) -> None:  # noqa: N802
        if not self._allowed():
            return
        url = urlsplit(self.path)
        params = parse_qs(url.query)
        service = self.server.service
        if url.path == "/":
            page = _PAGE.read_text(encoding="utf-8").replace("__QANY_TOKEN__", self.server.token)
            self._send(200, page.encode("utf-8"), "text/html; charset=utf-8")
        elif url.path == "/api/search":
            query = _first(params, "q")
            if not query:
                self._json({"error": "q is required"}, 400)
                return
            kind = _first(params, "kind") or "text"
            if kind not in KINDS:
                self._json({"error": f"unknown kind: {kind}"}, 400)
                return
            try:
                limit = int(_first(params, "n") or "20")
            except ValueError:
                self._json({"error": "n must be a number"}, 400)
                return
            ext, source, only_in = _first(params, "ext"), _first(params, "source"), _first(params, "only_in")
            deep = _first(params, "deep") == "1"
            args = ["search", query, "--kind", kind, "--json", "-n", str(limit)]
            if ext:
                args += ["--ext", ext]
            if source:
                args += ["--source", source]
            if only_in:
                args += ["--only-in", only_in]
            if deep:
                args.append("--deep")
            self._json(
                _reply(
                    args,
                    lambda: service.search(
                        query,
                        kind=kind,
                        limit=limit,
                        source=source or None,
                        exts=[e for e in ext.split(",") if e] or None,
                        only_in=only_in or None,
                        deep=deep,
                    ),
                )
            )
        elif url.path == "/api/get":
            path = _first(params, "path")
            args = ["get", path, "--json"]
            page_number, lines = None, None
            try:
                if value := _first(params, "page"):
                    args += ["--page", value]
                    page_number = int(value)
                elif value := _first(params, "lines"):
                    args += ["--lines", value]
                    start, _, end = value.partition("-")
                    lines = (int(start), int(end or start))
            except ValueError:
                self._json({"error": "page and lines must be numbers"}, 400)
                return
            self._json(_reply(args, lambda: service.get(path, page=page_number, lines=lines)))
        elif url.path == "/api/status":
            self._json(_reply(["status", "--json"], service.status))
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self) -> None:  # noqa: N802
        if not self._allowed():
            return
        length = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._json({"error": "invalid JSON"}, 400)
            return
        if self.path == "/api/index":
            reply = _reply(["index", "--json"], self.server.service.index)
            if self.server.watcher:
                self.server.watcher.sync()
            self._json(reply)
        elif self.path == "/api/open":
            path = Path(str(body.get("path", "")))
            if not path.is_absolute() or not path.exists():
                self._json({"error": "no such path"}, 400)
                return
            command = ["open", "-R", str(path)] if body.get("reveal") else ["open", str(path)]
            result = subprocess.run(command, capture_output=True, text=True)
            self._json({"command": shlex.join(command), "exit_code": result.returncode})
        else:
            self._json({"error": "not found"}, 404)


class GuiServer(ThreadingHTTPServer):
    daemon_threads = True

    def server_bind(self) -> None:
        # HTTPServer.server_bind looks up the host's FQDN, which can stall for many seconds.
        socketserver.TCPServer.server_bind(self)
        self.server_name = "127.0.0.1"
        self.server_port = self.server_address[1]

    def __init__(
        self, port: int, config: Config | None = None, embedder_factory=None, reranker_factory=None
    ):
        super().__init__(("127.0.0.1", port), Handler)
        self.config = config or load_config()
        self.service = Service(self.config, embedder_factory, reranker_factory)
        self.watcher = None
        self.token = secrets.token_urlsafe(24)
        actual = self.server_address[1]
        self.port = actual
        self.allowed_hosts = {f"127.0.0.1:{actual}", f"localhost:{actual}"}
        self.url = f"http://127.0.0.1:{actual}/"


def serve(port: int = 8765, open_browser: bool = True, watch: bool = True) -> int:
    try:
        server = GuiServer(port)
    except OSError as e:
        print(f"qany: cannot listen on port {port}: {e}", file=sys.stderr)
        return 1
    print(f"qany: serving {server.url}  (Ctrl+C to stop)", flush=True)
    server.service.warm_up()
    if watch:
        from ..watch import Watcher

        def indexed(source: str, result: dict) -> None:
            for report in result["reports"]:
                changed = report["added"] + report["updated"] + report["removed"]
                if changed:
                    print(
                        f"qany: {source}: +{report['added']} added, ~{report['updated']} updated, "
                        f"-{report['removed']} removed",
                        flush=True,
                    )

        server.watcher = Watcher(server.service, on_indexed=indexed)
        server.watcher.start()
        print("qany: watching the registered folders for changes", flush=True)
    client.write_state(server.config, server.port, server.token)

    def stop(signum, frame):
        raise KeyboardInterrupt

    # `kill` should clean up the same way Ctrl+C does.
    signal.signal(signal.SIGTERM, stop)
    if open_browser:
        subprocess.run(["open", server.url], check=False)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        client.clear_state(server.config)
        if server.watcher:
            server.watcher.stop()
        server.server_close()
    return 0
