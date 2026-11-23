"""Convert the configured Hugging Face models to ONNX, for the "onnx" provider.

Run once with `qany model convert`. Needs PyTorch and transformers (the "local"
dependencies) and onnxscript; the converted model needs none of them. Writes model.onnx,
tokenizer.json and qany_model.json to <data dir>/models/<owner>--<name>. The embedding
model includes mean pooling and normalization, so it outputs finished vectors; the
reranking model outputs one relevance score per pair.
"""

from __future__ import annotations

import contextlib
import json
import shutil
import sys
import time
from pathlib import Path

from .providers.embedding import ProviderUnavailable
from .providers.onnx import model_dir


def _torch_modules():
    try:
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModel, AutoModelForSequenceClassification

        import onnxscript  # noqa: F401  (needed by torch.onnx.export)
    except ImportError as e:
        raise ProviderUnavailable(
            f"converting a model needs PyTorch, transformers and onnxscript ({e.name} is missing): "
            "`uv sync` in the repository, or install query-any[local]"
        ) from None
    return torch, snapshot_download, AutoModel, AutoModelForSequenceClassification


def convert(model: str, kind: str, out: Path | None = None) -> dict:
    """Convert one model; `kind` is "embedding" or "rerank". Returns what was written."""
    torch, snapshot_download, AutoModel, AutoModelForSequenceClassification = _torch_modules()
    final = out or model_dir(model)
    # Written beside the final place and swapped in at the end, so that a failed conversion
    # leaves nothing half-written and a running daemon never reads a partial file.
    out = final.with_name(final.name + ".partial")
    shutil.rmtree(out, ignore_errors=True)

    class MeanPooled(torch.nn.Module):
        """The encoder followed by sentence-transformers' mean pooling and normalization."""

        def __init__(self, encoder):
            super().__init__()
            self.encoder = encoder

        def forward(self, input_ids, attention_mask):
            hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            return torch.nn.functional.normalize(pooled, p=2, dim=1)

    class Scores(torch.nn.Module):
        def __init__(self, classifier):
            super().__init__()
            self.classifier = classifier

        def forward(self, input_ids, attention_mask):
            return self.classifier(input_ids=input_ids, attention_mask=attention_mask).logits[:, 0]

    started = time.perf_counter()
    source = Path(snapshot_download(model, allow_patterns=["*.json", "*.safetensors", "*.model"]))
    if kind == "embedding":
        wrapped = MeanPooled(AutoModel.from_pretrained(source, attn_implementation="eager"))
        output = "sentence_embedding"
    else:
        wrapped = Scores(AutoModelForSequenceClassification.from_pretrained(source, attn_implementation="eager"))
        output = "relevance_score"
    wrapped.eval()

    out.mkdir(parents=True, exist_ok=True)
    example = (torch.ones(2, 16, dtype=torch.long), torch.ones(2, 16, dtype=torch.long))
    batch, length = torch.export.Dim("batch"), torch.export.Dim("length", max=8192)
    # The exporter's progress lines go to stdout, which the CLI keeps for its own output.
    with torch.no_grad(), contextlib.redirect_stdout(sys.stderr):
        torch.onnx.export(
            wrapped,
            example,
            str(out / "model.onnx"),
            input_names=["input_ids", "attention_mask"],
            output_names=[output],
            dynamic_shapes=({0: batch, 1: length}, {0: batch, 1: length}),
            dynamo=True,
            external_data=False,
        )
    shutil.copy(source / "tokenizer.json", out / "tokenizer.json")
    (out / "qany_model.json").write_text(
        json.dumps(
            {
                "model": model,
                "kind": kind,
                "revision": source.name,
                "dimensions": int(wrapped.encoder.config.hidden_size) if kind == "embedding" else None,
                "output": output,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if final.exists():
        shutil.rmtree(final)
    out.rename(final)
    return {
        "model": model,
        "kind": kind,
        "path": str(final),
        "bytes": (final / "model.onnx").stat().st_size,
        "elapsed_ms": round((time.perf_counter() - started) * 1000),
    }
