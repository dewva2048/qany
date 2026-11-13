"""The operations a long-running process offers: search, read, status, index.

One Service lives for the life of the daemon. It keeps the models loaded and opens a
database connection per call, because calls arrive on different threads.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path

from .config import Config
from .index import describe_index, embed_pending, index_source
from .names import search_names
from .providers.embedding import LazyModel, ProviderUnavailable, get_embedder
from .providers.rerank import get_reranker
from .search import NoVectors, get_text, search_hybrid, search_semantic, search_text
from .store import Store

KINDS = ("text", "name", "semantic", "hybrid")


class ServiceError(Exception):
    """A request that cannot be answered; the message is meant for the person asking."""


class Service:
    def __init__(
        self,
        config: Config,
        embedder_factory: Callable[[], object] | None = None,
        reranker_factory: Callable[[], object] | None = None,
    ):
        self.config = config
        self.embedder = LazyModel(embedder_factory or (lambda: get_embedder(config)))
        self.reranker = LazyModel(reranker_factory or (lambda: get_reranker(config)))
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
        options = {"limit": limit, "source": source, "exts": exts}
        store = Store(self.config.db_path)
        try:
            if kind == "name":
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
        except (ProviderUnavailable, NoVectors) as e:
            raise ServiceError(str(e)) from None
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
            return describe_index(store, self.config)
        finally:
            store.close()

    def index(self, *, source: str | None = None, full: bool = False, embed: bool = True) -> dict:
        """Update the index for one source or all of them, then embed what is new."""
        with self._index_lock:
            store = Store(self.config.db_path)
            try:
                sources = [s for s in store.list_sources() if source in (None, s["name"])]
                if source is not None and not sources:
                    raise ServiceError(f"no such source: {source}")
                reports = [index_source(store, s, self.config, full=full).to_dict() for s in sources]
                embedding = None
                if embed and self.config.embedding_provider != "none" and store.vector_counts()[1]:
                    try:
                        embedding = embed_pending(store, self.embedder.get()).to_dict()
                    except ProviderUnavailable as e:
                        embedding = {"skipped": str(e)}
                return {"reports": reports, "embedding": embedding}
            finally:
                store.close()
