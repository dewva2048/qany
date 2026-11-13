"""Rerank providers: score how well each passage answers a query."""

from __future__ import annotations

import os
import threading
from typing import Protocol

from ..config import Config
from .embedding import ProviderUnavailable


class RerankUnavailable(ProviderUnavailable):
    pass


class Reranker(Protocol):
    name: str

    def score(self, query: str, passages: list[str]) -> list[float]: ...


class LocalReranker:
    """A sentence-transformers cross-encoder running on this machine."""

    def __init__(self, model: str, max_tokens: int, batch_size: int):
        os.environ.setdefault("TQDM_DISABLE", "1")
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        try:
            from sentence_transformers import CrossEncoder
            from transformers.utils import logging as transformers_logging
        except ImportError:
            raise RerankUnavailable(
                "local reranking needs sentence-transformers: `uv sync` in the repository, "
                "or install query-any[local]"
            ) from None
        transformers_logging.set_verbosity_error()
        transformers_logging.disable_progress_bar()
        try:
            # Skips the network round trips the hub client makes when the model is already cached.
            self._model = CrossEncoder(model, max_length=max_tokens, local_files_only=True)
        except Exception:
            self._model = CrossEncoder(model, max_length=max_tokens)
        self._batch_size = batch_size
        # Servers call this from several threads; the model runs one batch at a time.
        self._lock = threading.Lock()
        self.name = model

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        with self._lock:
            scores = self._model.predict(
                [(query, passage) for passage in passages],
                batch_size=self._batch_size,
                show_progress_bar=False,
            )
        return [float(s) for s in scores]


def get_reranker(config: Config) -> Reranker:
    """Return the configured reranker, or raise RerankUnavailable with the reason."""
    provider = config.rerank_provider
    if provider == "none":
        raise RerankUnavailable('reranking is disabled (rerank.provider = "none")')
    if provider in ("auto", "local"):
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        return LocalReranker(config.rerank_model, config.rerank_max_tokens, config.rerank_batch)
    raise RerankUnavailable(f"unknown rerank provider: {provider}")
