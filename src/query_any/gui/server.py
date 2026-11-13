"""Local web GUI that drives the qany CLI.

The server holds no search logic of its own. Most requests run a `qany ... --json`
subprocess and relay its output, so what the page shows is exactly what the CLI returns.
Semantic and hybrid searches call the same search functions in this process instead,
because a subprocess would load the embedding model again for every query.
"""

from __future__ import annotations

import json
import secrets
import shlex
import socketserver
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from ..config import Config, load_config
from ..providers.embedding import LazyModel, ProviderUnavailable, get_embedder
from ..providers.rerank import get_reranker
from ..search import NoVectors, search_hybrid, search_semantic
from ..store import Store

_PAGE = Path(__file__).with_name("index.html")
_CLI = [sys.executable, "-m", "query_any.cli"]
_TOKEN_HEADER = "X-Qany-Token"
_INDEX_TIMEOUT_SECONDS = 3600
_TIMEOUT_SECONDS = 60
_KINDS = {"text", "name", "semantic", "hybrid"}
_MODEL_KINDS = {"semantic": search_semantic, "hybrid": search_hybrid}


def run_cli(args: list[str], timeout: int = _TIMEOUT_SECONDS) -> dict:
    """Run a qany subcommand and return its parsed JSON output with timing."""
    started = time.perf_counter()
    try:
        process = subprocess.run(_CLI + args, capture_output=True, text=True, timeout=timeout)
        code, stdout, stderr = process.returncode, process.stdout, process.stderr
    except subprocess.TimeoutExpired:
        code, stdout, stderr = -1, "", f"timed out after {timeout} s"
    data = None
    if code == 0:
        try:
            data = json.loads(stdout)
        except json.JSONDecodeError:
            stderr = stderr or "CLI did not return JSON"
    return {
        "command": shlex.join(["qany"] + args),
        "exit_code": code,
        "elapsed_ms": round((time.perf_counter() - started) * 1000),
        "data": data,
        "error": (stderr.strip() or f"exit code {code}") if data is None else None,
    }


def _first(params: dict, key: str) -> str:
    return params.get(key, [""])[0].strip()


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
        if url.path == "/":
            page = _PAGE.read_text(encoding="utf-8").replace("__QANY_TOKEN__", self.server.token)
            self._send(200, page.encode("utf-8"), "text/html; charset=utf-8")
        elif url.path == "/api/search":
            query = _first(params, "q")
            if not query:
                self._json({"error": "q is required"}, 400)
                return
            kind = _first(params, "kind") or "text"
            if kind not in _KINDS:
                self._json({"error": f"unknown kind: {kind}"}, 400)
                return
            args = ["search", query, "--kind", kind, "--json", "-n", _first(params, "n") or "20"]
            if ext := _first(params, "ext"):
                args += ["--ext", ext]
            if kind == "hybrid" and _first(params, "deep") == "1":
                args.append("--deep")
            if kind in _MODEL_KINDS:
                self._json(self.server.search_with_model(kind, query, args))
            else:
                self._json(run_cli(args))
        elif url.path == "/api/get":
            args = ["get", _first(params, "path"), "--json"]
            if page_number := _first(params, "page"):
                args += ["--page", page_number]
            elif lines := _first(params, "lines"):
                args += ["--lines", lines]
            self._json(run_cli(args))
        elif url.path == "/api/status":
            self._json(run_cli(["status", "--json"]))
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
            self._json(run_cli(["index", "--json"], timeout=_INDEX_TIMEOUT_SECONDS))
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
        self.embedder = LazyModel(embedder_factory or (lambda: get_embedder(self.config)))
        self.reranker = LazyModel(reranker_factory or (lambda: get_reranker(self.config)))
        self.token = secrets.token_urlsafe(24)
        actual = self.server_address[1]
        self.allowed_hosts = {f"127.0.0.1:{actual}", f"localhost:{actual}"}
        self.url = f"http://127.0.0.1:{actual}/"

    def search_with_model(self, kind: str, query: str, args: list[str]) -> dict:
        """Answer in the shape of `run_cli`, using the embedding model this process keeps loaded."""
        started = time.perf_counter()
        limit = int(args[args.index("-n") + 1])
        exts = [e for e in args[args.index("--ext") + 1].split(",") if e] if "--ext" in args else None
        data, error = None, None
        store = Store(self.config.db_path)
        try:
            extra = {}
            if "--deep" in args:
                extra = {"reranker": self.reranker.get(), "rerank_depth": self.config.rerank_depth}
            data = _MODEL_KINDS[kind](store, self.embedder.get(), query, limit=limit, exts=exts, **extra)
        except (ProviderUnavailable, NoVectors, ValueError) as e:
            error = str(e)
        finally:
            store.close()
        return {
            "command": shlex.join(["qany"] + args),
            "exit_code": 0 if error is None else 1,
            "elapsed_ms": round((time.perf_counter() - started) * 1000),
            "data": data,
            "error": error,
        }


def serve(port: int = 8765, open_browser: bool = True) -> int:
    try:
        server = GuiServer(port)
    except OSError as e:
        print(f"qany: cannot listen on port {port}: {e}", file=sys.stderr)
        return 1
    print(f"qany gui: {server.url}  (Ctrl+C to stop)", flush=True)
    server.embedder.warm_up(lambda model: model.embed_query("warm up"))
    if open_browser:
        subprocess.run(["open", server.url], check=False)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0
