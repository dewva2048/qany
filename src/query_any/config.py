from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from . import system
from .workspace import DEFAULT, Workspace, resolve

DEFAULT_EXCLUDES = [
    ".git/",
    "node_modules/",
    "__pycache__/",
    ".venv/",
    "venv/",
    "dist/",
    "build/",
    "target/",
    "*.lock",
    "*.min.js",
    "*.min.css",
]


@dataclass
class Config:
    db_path: Path
    # The workspace this index belongs to; None when QANY_DB points at an index directly.
    workspace: str | None = "default"
    # Why that workspace was chosen, for showing to the user.
    workspace_reason: str = ""
    excludes: list[str] = field(default_factory=lambda: list(DEFAULT_EXCLUDES))
    include_hidden: bool = False
    respect_gitignore: bool = True
    max_file_bytes: int = 50 * 1024 * 1024
    chunk_max_chars: int = 1200
    # All but "none" run the model on this machine: "local" with PyTorch, "onnx" with ONNX
    # Runtime (after `qany model convert`), "auto" with whichever suits the task.
    embedding_provider: str = "auto"
    embedding_model: str = "cl-nagoya/ruri-v3-30m"
    embedding_max_tokens: int = 1024
    embedding_batch: int = 16
    # Reranking for the deep search mode; providers as for embedding.
    rerank_provider: str = "auto"
    rerank_model: str = "cl-nagoya/ruri-v3-reranker-310m"
    rerank_max_tokens: int = 512
    rerank_batch: int = 8
    # How many of the top results the deep mode rescores.
    rerank_depth: int = 10


def default_config_path() -> Path:
    if env := os.environ.get("QANY_CONFIG"):
        return Path(env)
    return system.config_dir() / "config.toml"


def _read(path: Path) -> dict:
    if not path.is_file():
        return {}
    with path.open("rb") as f:
        return tomllib.load(f)


def load_config(workspace: Workspace | None = None) -> Config:
    """Settings for one workspace: the global config file, overridden section by section
    by the workspace's own config.toml. Without `workspace`, the one in effect is used."""
    data = _read(default_config_path())
    if env_db := os.environ.get("QANY_DB"):
        # An index named directly (tests, evaluation) stands outside the workspaces.
        name, reason, db_path = None, "QANY_DB is set", Path(env_db)
    else:
        workspace = workspace or resolve()
        name, reason, db_path = workspace.name, workspace.reason, workspace.db_path
        if name == DEFAULT and data.get("db_path"):
            db_path = Path(data["db_path"])
        for section, values in _read(workspace.config_path).items():
            if isinstance(values, dict):
                data[section] = {**data.get(section, {}), **values}

    index = data.get("index", {})
    chunk = data.get("chunk", {})
    embedding = data.get("embedding", {})
    rerank = data.get("rerank", {})
    config = Config(db_path=db_path.expanduser(), workspace=name, workspace_reason=reason)
    if "excludes" in index:
        config.excludes = list(index["excludes"])
    config.excludes += list(index.get("extra_excludes", []))
    config.include_hidden = bool(index.get("include_hidden", config.include_hidden))
    config.respect_gitignore = bool(index.get("respect_gitignore", config.respect_gitignore))
    config.max_file_bytes = int(index.get("max_file_bytes", config.max_file_bytes))
    config.chunk_max_chars = int(chunk.get("max_chars", config.chunk_max_chars))
    config.embedding_provider = str(embedding.get("provider", config.embedding_provider))
    config.embedding_model = str(embedding.get("model", config.embedding_model))
    config.embedding_max_tokens = int(embedding.get("max_tokens", config.embedding_max_tokens))
    config.embedding_batch = int(embedding.get("batch", config.embedding_batch))
    config.rerank_provider = str(rerank.get("provider", config.rerank_provider))
    config.rerank_model = str(rerank.get("model", config.rerank_model))
    config.rerank_max_tokens = int(rerank.get("max_tokens", config.rerank_max_tokens))
    config.rerank_batch = int(rerank.get("batch", config.rerank_batch))
    config.rerank_depth = int(rerank.get("depth", config.rerank_depth))
    return config
