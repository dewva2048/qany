"""Embedding and reranking with ONNX Runtime: the same models as the "local" provider,
converted once with scripts/export_onnx.py, and run without PyTorch."""

from __future__ import annotations

import json
import threading
from pathlib import Path

from .. import system
from .embedding import EmbeddingUnavailable, ProviderUnavailable, prefixes_for


def model_dir(model: str) -> Path:
    """Where a converted model is kept."""
    return system.data_dir() / "models" / model.replace("/", "--")


def converted(model: str) -> bool:
    return (model_dir(model) / "qany_model.json").is_file()


class _Model:
    """A converted model and its tokenizer. Runs one batch at a time, since the daemon calls
    it from several threads."""

    def __init__(self, model: str, kind: str, max_tokens: int, error: type[ProviderUnavailable]):
        directory = model_dir(model)
        try:
            meta = json.loads((directory / "qany_model.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise error(
                f"no ONNX version of {model} in {directory}; convert it with "
                "`qany model convert`, or set provider = \"local\""
            ) from None
        if meta.get("kind") != kind:
            raise error(f"{directory} holds a {meta.get('kind')} model, not a {kind} model")
        try:
            import onnxruntime
            from tokenizers import Tokenizer
        except ImportError:
            raise error("the onnx provider needs onnxruntime and tokenizers: install query-any[onnx]") from None

        self.meta = meta
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_tokens)
        options = onnxruntime.SessionOptions()
        options.log_severity_level = 3
        self.session = onnxruntime.InferenceSession(
            str(directory / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self._lock = threading.Lock()

    def run(self, encodings, batch_size: int):
        import numpy as np

        outputs = []
        for start in range(0, len(encodings), batch_size):
            batch = encodings[start : start + batch_size]
            width = max(len(e.ids) for e in batch)
            ids = np.zeros((len(batch), width), dtype=np.int64)
            mask = np.zeros((len(batch), width), dtype=np.int64)
            for row, encoding in enumerate(batch):
                ids[row, : len(encoding.ids)] = encoding.ids
                mask[row, : len(encoding.ids)] = 1
            with self._lock:
                (result,) = self.session.run(None, {"input_ids": ids, "attention_mask": mask})
            outputs.append(result)
        return np.concatenate(outputs) if outputs else np.zeros((0,))


class OnnxEmbedder:
    def __init__(self, model: str, max_tokens: int, batch_size: int):
        self._model = _Model(model, "embedding", max_tokens, EmbeddingUnavailable)
        self._batch_size = batch_size
        self.name = model
        self.dimensions = int(self._model.meta["dimensions"])
        self._query_prefix, self._document_prefix = prefixes_for(model)

    def _encode(self, texts: list[str]) -> list[bytes]:
        # Long texts first, so each batch pads to a similar length.
        order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
        encodings = self._model.tokenizer.encode_batch([texts[i] for i in order])
        vectors = self._model.run(encodings, self._batch_size)
        result: list[bytes] = [b""] * len(texts)
        for position, index in enumerate(order):
            result[index] = vectors[position].astype("<f4").tobytes()
        return result

    def embed_documents(self, texts: list[str]) -> list[bytes]:
        return self._encode([self._document_prefix + t for t in texts])

    def embed_query(self, text: str) -> bytes:
        return self._encode([self._query_prefix + text])[0]


class OnnxReranker:
    def __init__(self, model: str, max_tokens: int, batch_size: int):
        from .rerank import RerankUnavailable

        self._model = _Model(model, "rerank", max_tokens, RerankUnavailable)
        self._batch_size = batch_size
        self.name = model

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        encodings = self._model.tokenizer.encode_batch([(query, p) for p in passages])
        return [float(s) for s in self._model.run(encodings, self._batch_size)]
