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
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from . import client, system, workspace
from .service import KINDS, Hub, Service, ServiceError

_PAGE = Path(__file__).parent / "gui" / "index.html"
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
    server: "Daemon"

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

    def _service(self, name: str | None) -> Service | None:
        """The service for a workspace; replies with the reason and returns None if there is none."""
        try:
            return self.server.hub.get(name)
        except ServiceError as e:
            self._json({"command": "", "exit_code": 1, "elapsed_ms": 0, "data": None, "error": str(e)})
            return None

    def do_GET(self) -> None:  # noqa: N802
        if not self._allowed():
            return
        url = urlsplit(self.path)
        params = parse_qs(url.query)
        if url.path == "/":
            page = _PAGE.read_text(encoding="utf-8").replace("__QANY_TOKEN__", self.server.token)
            self._send(200, page.encode("utf-8"), "text/html; charset=utf-8")
            return
        if url.path == "/api/workspaces":
            self._json({**self.server.hub.workspaces(), "initial": self.server.initial})
            return
        # Without a workspace the global default answers, so callers with no folder or
        # terminal of their own (Raycast) follow `qany workspace use`.
        name = _first(params, "workspace") or None
        service = self._service(name)
        if service is None:
            return
        scope = ["-w", name] if name else []
        if url.path == "/api/search":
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
            args = [*scope, "search", query, "--kind", kind, "--json", "-n", str(limit)]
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
            args = [*scope, "get", path, "--json"]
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
            self._json(_reply([*scope, "status", "--json"], service.status))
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
            name = str(body.get("workspace") or "") or None
            service = self._service(name)
            if service is None:
                return
            reply = _reply([*(["-w", name] if name else []), "index", "--json"], service.index)
            self.server.sync_watcher(service)
            self._json(reply)
        elif self.path == "/api/workspaces/use":
            name = str(body.get("name") or "")
            self._json(_reply(["workspace", "use", name], lambda: self.server.hub.use(name)))
        elif self.path == "/api/open":
            path = Path(str(body.get("path", "")))
            if not path.is_absolute() or not path.exists():
                self._json({"error": "no such path"}, 400)
                return
            command, code = system.open_path(path, reveal=bool(body.get("reveal")))
            self._json({"command": shlex.join(command), "exit_code": code})
        else:
            self._json({"error": "not found"}, 404)


class Daemon(ThreadingHTTPServer):
    daemon_threads = True

    def server_bind(self) -> None:
        # HTTPServer.server_bind looks up the host's FQDN, which can stall for many seconds.
        socketserver.TCPServer.server_bind(self)
        self.server_name = "127.0.0.1"
        self.server_port = self.server_address[1]

    def __init__(self, port: int, target: Service | Hub, watch: bool = False, on_indexed=None):
        super().__init__(("127.0.0.1", port), Handler)
        # A single Service means a daemon for that one index (QANY_DB, tests).
        self.hub = target if isinstance(target, Hub) else Hub(fixed=target)
        self.hub.on_new = self._started
        self.initial: str | None = None
        self._watch = watch
        self._on_indexed = on_indexed
        self._watchers: dict[int, object] = {}
        self.token = secrets.token_urlsafe(24)
        actual = self.server_address[1]
        self.port = actual
        self.allowed_hosts = {f"127.0.0.1:{actual}", f"localhost:{actual}"}
        self.url = f"http://127.0.0.1:{actual}/"

    def _started(self, service: Service) -> None:
        if not self._watch:
            return
        from .watch import Watcher

        name = service.config.workspace
        watcher = Watcher(
            service,
            on_indexed=(lambda source, result: self._on_indexed(name, source, result))
            if self._on_indexed
            else None,
        )
        watcher.start()
        self._watchers[id(service)] = watcher

    def sync_watcher(self, service: Service) -> None:
        watcher = self._watchers.get(id(service))
        if watcher:
            watcher.sync()

    def stop_watching(self) -> None:
        for watcher in self._watchers.values():
            watcher.stop()


def serve(service: Service, port: int = 8765, open_browser: bool = True, watch: bool = True) -> int:
    """Run the daemon. `service` is the workspace the command was started for: the one the
    search page opens on. Started for an index named with QANY_DB, it serves only that."""

    def indexed(name: str | None, source: str, result: dict) -> None:
        for report in result["reports"]:
            changed = report["added"] + report["updated"] + report["removed"]
            if changed:
                label = f"{name}/{source}" if name else source
                print(
                    f"qany: {label}: +{report['added']} added, ~{report['updated']} updated, "
                    f"-{report['removed']} removed",
                    flush=True,
                )

    single = service.config.workspace is None
    try:
        server = Daemon(port, service if single else Hub(), watch=watch, on_indexed=indexed)
    except OSError as e:
        print(f"qany: cannot listen on port {port}: {e}", file=sys.stderr)
        return 1
    print(f"qany: serving {server.url}  (Ctrl+C to stop)", flush=True)
    if single:
        server._started(service)
        service.warm_up()
    else:
        server.initial = service.config.workspace
        server.hub.get(server.initial).warm_up()
        # Open every workspace that has an index, so that its folders are watched.
        for name in workspace.names():
            if workspace.Workspace(name).db_path.exists():
                server.hub.get(name)
        client.write_state(server.port, server.token)
    if watch:
        print("qany: watching the registered folders for changes", flush=True)

    def stop(signum, frame):
        raise KeyboardInterrupt

    # `kill` should clean up the same way Ctrl+C does.
    signal.signal(signal.SIGTERM, stop)
    if open_browser:
        system.open_url(server.url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if not single:
            client.clear_state()
        server.stop_watching()
        server.server_close()
    return 0
