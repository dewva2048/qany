"""MCP server: the same searches as the CLI, for AI agents, over stdio.

The process stays alive between calls, so the embedding model is loaded once.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from . import __version__
from .config import Config
from .index import describe_index
from .names import NameSearchError, search_names
from .providers.embedding import EmbeddingUnavailable, get_embedder
from .search import NoVectors, get_text, search_hybrid, search_semantic, search_text
from .store import Store

_INSTRUCTIONS = """\
Searches files on the user's computer.

- `search` looks inside documents (text, Markdown, PDF, Office, HTML, ...) but only in the
  folders the user registered for indexing; `status` lists those folders.
- `find_files` matches file and folder names across the whole computer, indexed or not.
- `get` returns the extracted text of a file that `search` found. Search results carry the
  page or line of the best match, which `get` accepts to read just that part.

Snippets mark the matched words with << and >>.
"""

_MAX_LIMIT = 50
_DEFAULT_GET_CHARS = 20_000


class _LazyEmbedder:
    """Loads the embedding model on first use and keeps it for the life of the process."""

    def __init__(self, factory: Callable[[], object]):
        self._factory = factory
        self._lock = threading.Lock()
        self._embedder = None
        self._error: EmbeddingUnavailable | None = None

    def get(self):
        with self._lock:
            if self._error is not None:
                raise self._error
            if self._embedder is None:
                try:
                    self._embedder = self._factory()
                except EmbeddingUnavailable as e:
                    self._error = e
                    raise
            return self._embedder

    def warm_up(self) -> None:
        def load() -> None:
            try:
                self.get().embed_query("warm up")
            except Exception:
                # The search that needs the model reports the reason.
                pass

        threading.Thread(target=load, name="qany-embedder-warm-up", daemon=True).start()


def _limit(value: int) -> int:
    return max(1, min(value, _MAX_LIMIT))


def build_server(
    config: Config, embedder_factory: Callable[[], object] | None = None
) -> tuple[MCPServer, _LazyEmbedder]:
    embedder = _LazyEmbedder(embedder_factory or (lambda: get_embedder(config)))
    server = MCPServer("query_any", instructions=_INSTRUCTIONS, version=__version__, log_level="WARNING")

    def open_store() -> Store:
        # Tools run on worker threads, and a SQLite connection belongs to one thread.
        return Store(config.db_path)

    @server.tool()
    def search(
        query: str,
        kind: Literal["hybrid", "text", "semantic"] = "hybrid",
        limit: int = 10,
        source: str | None = None,
        extensions: list[str] | None = None,
    ) -> dict[str, Any]:
        """Search the contents of indexed files. Returns one result per file, best first,
        with the path, a snippet, and the page or line of the best match.

        kind: "hybrid" (default) combines the two below and suits most queries, including
          questions and descriptions in a different language from the document.
          "text" finds the query's space-separated words literally; files containing them
          all, in the order written, come first. "semantic" matches by meaning only.
        limit: number of results, 1 to 50.
        source: restrict to one indexed folder, by the name `status` shows.
        extensions: restrict to file types, e.g. ["pdf", "md"].
        """
        store = open_store()
        try:
            options = {"limit": _limit(limit), "source": source, "exts": extensions or None}
            if kind == "text":
                return search_text(store, query, **options)
            run = search_semantic if kind == "semantic" else search_hybrid
            try:
                return run(store, embedder.get(), query, **options)
            except (EmbeddingUnavailable, NoVectors) as e:
                if kind == "semantic":
                    raise ToolError(f"semantic search is unavailable: {e}") from None
                data = search_text(store, query, **options)
                data["note"] = f"semantic search is unavailable, so these are text matches only: {e}"
                return data
        finally:
            store.close()

    @server.tool()
    def find_files(
        query: str,
        limit: int = 20,
        extensions: list[str] | None = None,
        directory: str | None = None,
    ) -> dict[str, Any]:
        """Find files and folders by name anywhere on the computer (not only indexed folders).
        Every space-separated word must appear in the name; case is ignored.

        limit: number of results, 1 to 50.
        extensions: restrict to file types, e.g. ["pdf", "md"].
        directory: only look under this folder.
        """
        only_in = str(Path(directory).expanduser()) if directory else None
        try:
            return search_names(query, limit=_limit(limit), exts=extensions or None, only_in=only_in)
        except NameSearchError as e:
            raise ToolError(str(e)) from None

    @server.tool()
    def get(
        path: str,
        page: int | None = None,
        line_start: int | None = None,
        line_end: int | None = None,
        offset: int = 0,
        max_chars: int = _DEFAULT_GET_CHARS,
    ) -> dict[str, Any]:
        """Read the extracted text of an indexed file (the text `search` matches against).

        page: only this page (PDF and other paginated formats; `pages` in the result lists them).
        line_start, line_end: only these lines (formats without pages).
        offset, max_chars: the slice of the selected text to return. When `truncated` is
          true, call again with `offset` set to `next_offset` to continue.
        """
        if page is not None and (line_start is not None or line_end is not None):
            raise ToolError("give either page or line_start/line_end, not both")
        lines = None
        if line_start is not None or line_end is not None:
            start = line_start if line_start is not None else 1
            lines = (start, line_end if line_end is not None else 10**9)
        expanded = Path(path).expanduser()
        store = open_store()
        try:
            data = get_text(store, str(expanded.resolve()), page=page, lines=lines)
            if data is None:
                data = get_text(store, str(expanded.absolute()), page=page, lines=lines)
        finally:
            store.close()
        if data is None:
            raise ToolError(f"not indexed: {path} (only files in indexed folders can be read; see status)")
        if data["status"] == "failed":
            raise ToolError(f"text extraction failed for {path}: {data['error']}")
        text = data["text"]
        start = max(0, offset)
        end = start + max(1, max_chars)
        data["text"] = text[start:end]
        data["total_chars"] = len(text)
        data["truncated"] = end < len(text)
        if data["truncated"]:
            data["next_offset"] = end
        return data

    @server.tool()
    def status() -> dict[str, Any]:
        """Show which folders are indexed, how many files and of what types, whether
        semantic search is ready, and which files could not be read."""
        store = open_store()
        try:
            return describe_index(store, config)
        finally:
            store.close()

    return server, embedder


def serve(config: Config) -> None:
    server, embedder = build_server(config)
    embedder.warm_up()
    server.run("stdio")
