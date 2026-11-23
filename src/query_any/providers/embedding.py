"""Embedding providers. Vectors are returned as little-endian float32 bytes, unit length."""

from __future__ import annotations

import importlib.util
import logging
import os
import sys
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


def prefixes_for(model: str) -> tuple[str, str]:
    """The (query, document) prefixes a model family was trained with."""
    return next((pair for family, pair in _PREFIXES.items() if model.startswith(family)), ("", ""))


class ProviderUnavailable(Exception):
    """A model the search needs cannot be used; the message says why."""


class EmbeddingUnavailable(ProviderUnavailable):
    pass


def use_cached_models_only() -> None:
    """Keeps the Hugging Face libraries from contacting huggingface.co, which they otherwise
    do on every model load (to check for updates, and once a day for their own registry).
    Models are downloaded only by `qany model convert`. Call before importing them."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    constants = sys.modules.get("huggingface_hub.constants")
    if constants is not None:  # imported earlier, so it has already read the variable
        constants.HF_HUB_OFFLINE = True
    try:
        from huggingface_hub.utils import logging as hub_logging
    except ImportError:
        return
    hub_logging.set_verbosity_error()  # "Could not reach the Hub ... using the cached copy"


def not_downloaded(model: str, error: type[ProviderUnavailable]) -> ProviderUnavailable:
    return error(f"{model} is not downloaded; download it with `qany model convert`")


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
        use_cached_models_only()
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
            self._model = SentenceTransformer(model)
        except OSError:
            raise not_downloaded(model, EmbeddingUnavailable) from None
        self._model.max_seq_length = min(self._model.max_seq_length or max_tokens, max_tokens)
        self._batch_size = batch_size
        # A daemon searches and indexes on different threads; the model runs one batch at a time.
        self._lock = threading.Lock()
        self.name = model
        self.dimensions = len(self._model.encode([""])[0])
        self._query_prefix, self._document_prefix = prefixes_for(model)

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


def torch_installed() -> bool:
    return importlib.util.find_spec("sentence_transformers") is not None


# Below this many chunks an indexing job is not worth loading PyTorch for (seconds, ~750 MB).
_BULK_CHUNKS = 500


class AutoEmbedder:
    """The ONNX model for queries and small jobs, which it starts and runs faster; PyTorch,
    when installed, for large indexing jobs, which it runs several times faster on the GPU.
    Both give the same vectors, so an index can mix them."""

    def __init__(self, onnx: Embedder, local_factory: Callable[[], Embedder] | None):
        self._onnx = onnx
        self._local_factory = local_factory
        self.name = onnx.name
        self.dimensions = onnx.dimensions

    def embed_documents(self, texts: list[str]) -> list[bytes]:
        return self._onnx.embed_documents(texts)

    def embed_query(self, text: str) -> bytes:
        return self._onnx.embed_query(text)

    def for_bulk(self, count: int) -> Embedder:
        """The embedder for a job of `count` chunks. Not kept afterwards: a daemon should not
        hold PyTorch in memory for the occasional large job."""
        if count >= _BULK_CHUNKS and self._local_factory is not None:
            return self._local_factory()
        return self


def get_embedder(config: Config) -> Embedder:
    """Return the configured embedder, or raise EmbeddingUnavailable with the reason.

    "onnx" and "local" use that runtime only. "auto" uses ONNX when the model has been
    converted (`qany model convert`), with PyTorch for large indexing jobs, and PyTorch
    alone otherwise."""
    provider = config.embedding_provider
    args = (config.embedding_model, config.embedding_max_tokens, config.embedding_batch)
    if provider == "none":
        raise EmbeddingUnavailable("embedding is disabled (embedding.provider = \"none\")")
    # Keep tokenizer worker threads from warning when the CLI forks subprocesses.
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if provider == "local":
        return LocalEmbedder(*args)
    if provider in ("auto", "onnx"):
        from .onnx import OnnxEmbedder

        try:
            onnx = OnnxEmbedder(*args)
        except EmbeddingUnavailable:
            if provider == "onnx" or not torch_installed():
                raise
            return LocalEmbedder(*args)
        if provider == "onnx":
            return onnx
        return AutoEmbedder(onnx, (lambda: LocalEmbedder(*args)) if torch_installed() else None)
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
