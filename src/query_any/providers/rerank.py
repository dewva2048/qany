"""Rerank providers: score how well each passage answers a query."""

from __future__ import annotations

import logging
import os
import threading
from typing import Protocol

from ..config import Config
from .embedding import ProviderUnavailable, not_downloaded, torch_installed, use_cached_models_only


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
        logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(logging.ERROR)
        use_cached_models_only()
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
            self._model = CrossEncoder(model, max_length=max_tokens)
        except OSError:
            raise not_downloaded(model, RerankUnavailable) from None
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
    args = (config.rerank_model, config.rerank_max_tokens, config.rerank_batch)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    # On a Mac the PyTorch model runs on the GPU, several times faster than ONNX on the CPU,
    # so "auto" prefers it and uses ONNX only where PyTorch is not installed.
    if provider == "local" or (provider == "auto" and torch_installed()):
        return LocalReranker(*args)
    if provider in ("auto", "onnx"):
        from .onnx import OnnxReranker

        return OnnxReranker(*args)
    raise RerankUnavailable(f"unknown rerank provider: {provider}")
