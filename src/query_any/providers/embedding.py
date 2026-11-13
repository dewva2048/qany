"""Embedding providers. Vectors are returned as little-endian float32 bytes, unit length."""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Callable
from typing import Protocol

from ..config import Config

# (query prefix, document prefix) each model family was trained with.
_PREFIXES = {
    "cl-nagoya/ruri-v3": ("検索クエリ: ", "検索文書: "),
    "intfloat/multilingual-e5": ("query: ", "passage: "),
    "Qwen/Qwen3-Embedding": (
        "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:",
        "",
    ),
}


class ProviderUnavailable(Exception):
    """A model the search needs cannot be used; the message says why."""


class EmbeddingUnavailable(ProviderUnavailable):
    pass


class Embedder(Protocol):
    name: str
    dimensions: int

    def embed_documents(self, texts: list[str]) -> list[bytes]: ...

    def embed_query(self, text: str) -> bytes: ...


class LocalEmbedder:
    """A sentence-transformers model running on this machine."""

    def __init__(self, model: str, max_tokens: int, batch_size: int):
        # Model loading prints progress bars and notices; keep the CLI output clean.
        os.environ.setdefault("TQDM_DISABLE", "1")
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(logging.ERROR)
        try:
            from sentence_transformers import SentenceTransformer
            from transformers.utils import logging as transformers_logging
        except ImportError:
            raise EmbeddingUnavailable(
                "local embedding needs sentence-transformers: `uv sync` in the repository, "
                "or install query-any[local]"
            ) from None
        transformers_logging.set_verbosity_error()
        transformers_logging.disable_progress_bar()

        try:
            # Skips the network round trips the hub client makes when the model is already cached.
            self._model = SentenceTransformer(model, local_files_only=True)
        except Exception:
            self._model = SentenceTransformer(model)
        self._model.max_seq_length = min(self._model.max_seq_length or max_tokens, max_tokens)
        self._batch_size = batch_size
        # A daemon searches and indexes on different threads; the model runs one batch at a time.
        self._lock = threading.Lock()
        self.name = model
        self.dimensions = len(self._model.encode([""])[0])
        self._query_prefix, self._document_prefix = next(
            (pair for family, pair in _PREFIXES.items() if model.startswith(family)), ("", "")
        )

    def _encode(self, texts: list[str]) -> list[bytes]:
        with self._lock:
            vectors = self._model.encode(
                texts, batch_size=self._batch_size, normalize_embeddings=True, show_progress_bar=False
            )
        return [v.astype("<f4").tobytes() for v in vectors]

    def embed_documents(self, texts: list[str]) -> list[bytes]:
        return self._encode([self._document_prefix + t for t in texts])

    def embed_query(self, text: str) -> bytes:
        return self._encode([self._query_prefix + text])[0]


def get_embedder(config: Config) -> Embedder:
    """Return the configured embedder, or raise EmbeddingUnavailable with the reason."""
    provider = config.embedding_provider
    if provider == "none":
        raise EmbeddingUnavailable("embedding is disabled (embedding.provider = \"none\")")
    if provider in ("auto", "local"):
        # Keep tokenizer worker threads from warning when the CLI forks subprocesses.
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        return LocalEmbedder(config.embedding_model, config.embedding_max_tokens, config.embedding_batch)
    raise EmbeddingUnavailable(f"unknown embedding provider: {provider}")


class LazyModel:
    """Loads a model on first use and keeps it for the life of the process."""

    def __init__(self, factory: Callable[[], object]):
        self._factory = factory
        self._lock = threading.Lock()
        self._model = None
        self._error: ProviderUnavailable | None = None

    def get(self):
        with self._lock:
            if self._error is not None:
                raise self._error
            if self._model is None:
                try:
                    self._model = self._factory()
                except ProviderUnavailable as e:
                    self._error = e
                    raise
            return self._model

    def warm_up(self, use: Callable[[object], object]) -> None:
        """Load the model in the background and run it once through `use`."""

        def load() -> None:
            try:
                use(self.get())
            except Exception:
                # The search that needs the model reports the reason.
                pass

        threading.Thread(target=load, name="qany-model-warm-up", daemon=True).start()
