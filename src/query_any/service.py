"""Everything qany can do, as plain function calls: manage sources, index, search, read.

The CLI, the daemon and the MCP server are thin entry points over one Service. It loads
the models on first use and keeps them, and opens a database connection per call, because
in the daemon and the MCP server calls arrive on different threads.
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Callable
from pathlib import Path

from . import workspace
from .config import Config, load_config
from .index import describe_index, embed_pending, index_source
from .names import search_names
from .providers.embedding import LazyModel, ProviderUnavailable, get_embedder
from .providers.rerank import RerankUnavailable, get_reranker
from .search import NoVectors, get_text, search_hybrid, search_semantic, search_text
from .store import Store

KINDS = ("text", "name", "semantic", "hybrid")


class ServiceError(Exception):
    """A request that cannot be answered; the message is meant for the person asking."""


class ModelUnavailable(ServiceError):
    """The search needs a model that cannot be used. `what` is "embedding" (no model, or
    no vectors in the index) or "rerank"; a caller may retry without that part."""

    def __init__(self, what: str, message: str):
        super().__init__(message)
        self.what = what


class Service:
    def __init__(
        self,
        config: Config,
        embedder_factory: Callable[[], object] | None = None,
        reranker_factory: Callable[[], object] | None = None,
        embedder: LazyModel | None = None,
        reranker: LazyModel | None = None,
    ):
        self.config = config
        self.embedder = embedder or LazyModel(embedder_factory or (lambda: get_embedder(config)))
        self.reranker = reranker or LazyModel(reranker_factory or (lambda: get_reranker(config)))
        # Two index runs at once would extract the same files twice.
        self._index_lock = threading.Lock()

    def warm_up(self) -> None:
        self.embedder.warm_up(lambda model: model.embed_query("warm up"))

    def search(
        self,
        query: str,
        *,
        kind: str = "hybrid",
        limit: int = 10,
        source: str | None = None,
        exts: list[str] | None = None,
        only_in: str | None = None,
        deep: bool = False,
    ) -> dict:
        if kind not in KINDS:
            raise ServiceError(f"unknown kind: {kind}")
        if deep and kind != "hybrid":
            raise ServiceError("deep reranks hybrid results; use it with kind hybrid")
        data = self._search(query, kind, limit, source, exts, only_in, deep)
        data["workspace"] = self.config.workspace
        return data

    def _search(self, query, kind, limit, source, exts, only_in, deep) -> dict:
        options = {"limit": limit, "source": source, "exts": exts}
        store = Store(self.config.db_path)
        try:
            if kind == "name":
                if only_in:
                    only_in = str(Path(only_in).expanduser().resolve())
                return search_names(store, query, only_in=only_in, **options)
            if kind == "text":
                return search_text(store, query, **options)
            if kind == "semantic":
                return search_semantic(store, self.embedder.get(), query, **options)
            reranker = self.reranker.get() if deep else None
            return search_hybrid(
                store,
                self.embedder.get(),
                query,
                reranker=reranker,
                rerank_depth=self.config.rerank_depth,
                **options,
            )
        except RerankUnavailable as e:
            raise ModelUnavailable("rerank", str(e)) from None
        except (ProviderUnavailable, NoVectors) as e:
            raise ModelUnavailable("embedding", str(e)) from None
        finally:
            store.close()

    def get(self, path: str, *, page: int | None = None, lines: tuple[int, int] | None = None) -> dict:
        expanded = Path(path).expanduser()
        store = Store(self.config.db_path)
        try:
            data = get_text(store, str(expanded.resolve()), page=page, lines=lines)
            if data is None:
                data = get_text(store, str(expanded.absolute()), page=page, lines=lines)
        finally:
            store.close()
        if data is None:
            raise ServiceError(f"not indexed: {expanded.resolve()}")
        return data

    def status(self) -> dict:
        store = Store(self.config.db_path)
        try:
            return {
                "workspace": self.config.workspace,
                "workspace_reason": self.config.workspace_reason,
                **describe_index(store, self.config),
            }
        finally:
            store.close()

    def index(
        self,
        *,
        source: str | None = None,
        full: bool = False,
        embed: bool = True,
        on_file: Callable[[Path], None] | None = None,
        on_report: Callable[[dict], None] | None = None,
        on_embed: Callable[[int, int], None] | None = None,
    ) -> dict:
        """Update the index for one source or all of them, then embed what is new.

        The callbacks report progress: each file about to be extracted, each source's
        finished report, and the number of chunks embedded so far out of the total.
        """
        with self._index_lock:
            store = Store(self.config.db_path)
            try:
                sources = [s for s in store.list_sources() if source in (None, s["name"])]
                if source is not None and not sources:
                    raise ServiceError(f"no such source: {source}")
                if not sources:
                    raise ServiceError("no sources registered; add one with `qany source add <dir>`")
                reports = []
                for entry in sources:
                    report = index_source(store, entry, self.config, full=full, progress=on_file).to_dict()
                    reports.append(report)
                    if on_report:
                        on_report(report)
                embedding = None
                if embed and self.config.embedding_provider != "none" and self._needs_embedding(store):
                    try:
                        embedding = embed_pending(store, self.embedder.get(), progress=on_embed).to_dict()
                    except ProviderUnavailable as e:
                        embedding = {"skipped": str(e)}
                return {"reports": reports, "embedding": embedding}
            finally:
                store.close()

    def _needs_embedding(self, store: Store) -> bool:
        stored = store.vector_model()
        return stored is None or stored[0] != self.config.embedding_model or store.vector_counts()[1] > 0

    # models

    def convert_models(self, *, embedding: bool = True, rerank: bool = True) -> list[dict]:
        """Convert the configured models to ONNX (see convert.py)."""
        from .convert import convert

        jobs = [(self.config.embedding_model, "embedding")] if embedding else []
        jobs += [(self.config.rerank_model, "rerank")] if rerank else []
        try:
            return [convert(model, kind) for model, kind in jobs]
        except ProviderUnavailable as e:
            raise ServiceError(str(e)) from None

    # sources

    def add_source(self, directory: str, *, name: str | None = None, names_only: bool = False) -> dict:
        path = Path(directory).expanduser().resolve()
        if not path.is_dir():
            raise ServiceError(f"not a directory: {path}")
        name = name or path.name
        mode = "names" if names_only else "content"
        store = Store(self.config.db_path)
        try:
            store.add_source(name, str(path), mode)
        except sqlite3.IntegrityError:
            raise ServiceError(
                f"source name or path already registered: {name} ({path}); use --name to rename"
            ) from None
        finally:
            store.close()
        return {"name": name, "path": str(path), "mode": mode}

    def list_sources(self) -> list[dict]:
        return self.status()["sources"]

    def remove_source(self, name_or_path: str) -> None:
        as_path = str(Path(name_or_path).expanduser().resolve())
        store = Store(self.config.db_path)
        try:
            if not (store.remove_source(name_or_path) or store.remove_source(as_path)):
                raise ServiceError(f"no such source: {name_or_path}")
        finally:
            store.close()


class Hub:
    """The services of a process that answers for every workspace (the daemon).

    Workspaces configured with the same model share one loaded copy of it.
    """

    def __init__(self, fixed: Service | None = None, on_new: Callable[[Service], None] | None = None):
        # A process started for one index only (QANY_DB, tests) answers every request with it.
        self.fixed = fixed
        self.on_new = on_new
        self._services: dict[str, Service] = {}
        self._models: dict[tuple, LazyModel] = {}
        self._lock = threading.Lock()

    def _model(self, key: tuple, factory: Callable[[], object]) -> LazyModel:
        if key not in self._models:
            self._models[key] = LazyModel(factory)
        return self._models[key]

    def get(self, name: str | None = None) -> Service:
        """The service for a workspace; without a name, the global default."""
        if self.fixed is not None:
            return self.fixed
        try:
            chosen = workspace.resolve(name) if name else workspace.global_default()
        except workspace.WorkspaceError as e:
            raise ServiceError(str(e)) from None
        with self._lock:
            service = self._services.get(chosen.name)
            if service is None:
                config = load_config(chosen)
                service = Service(
                    config,
                    embedder=self._model(
                        ("embedding", config.embedding_provider, config.embedding_model,
                         config.embedding_max_tokens, config.embedding_batch),
                        lambda: get_embedder(config),
                    ),
                    reranker=self._model(
                        ("rerank", config.rerank_provider, config.rerank_model,
                         config.rerank_max_tokens, config.rerank_batch),
                        lambda: get_reranker(config),
                    ),
                )
                self._services[chosen.name] = service
                created = True
            else:
                created = False
        if created and self.on_new:
            self.on_new(service)
        return service

    def workspaces(self) -> dict:
        if self.fixed is not None:
            name = self.fixed.config.workspace
            return {"workspaces": [name] if name else [], "default": name}
        return {"workspaces": workspace.names(), "default": workspace.global_default().name}

    def use(self, name: str) -> dict:
        if self.fixed is not None:
            raise ServiceError("this daemon serves a single index")
        try:
            workspace.use(name)
        except workspace.WorkspaceError as e:
            raise ServiceError(str(e)) from None
        return self.workspaces()
