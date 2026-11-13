from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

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
    excludes: list[str] = field(default_factory=lambda: list(DEFAULT_EXCLUDES))
    include_hidden: bool = False
    respect_gitignore: bool = True
    max_file_bytes: int = 50 * 1024 * 1024
    chunk_max_chars: int = 1200
    # "auto" and "local" run a model on this machine; "none" turns semantic search off.
    embedding_provider: str = "auto"
    embedding_model: str = "cl-nagoya/ruri-v3-30m"
    embedding_max_tokens: int = 1024
    embedding_batch: int = 16
    # Reranking for the deep search mode. "none" turns it off.
    rerank_provider: str = "auto"
    rerank_model: str = "cl-nagoya/ruri-v3-reranker-310m"
    rerank_max_tokens: int = 512
    rerank_batch: int = 8
    # How many of the top results the deep mode rescores.
    rerank_depth: int = 10


def default_config_path() -> Path:
    if env := os.environ.get("QANY_CONFIG"):
        return Path(env)
    return Path.home() / ".config" / "query_any" / "config.toml"


def default_db_path() -> Path:
    return Path.home() / ".local" / "share" / "query_any" / "index.sqlite"


def load_config(path: Path | None = None) -> Config:
    path = path or default_config_path()
    data: dict = {}
    if path.is_file():
        with path.open("rb") as f:
            data = tomllib.load(f)

    index = data.get("index", {})
    chunk = data.get("chunk", {})
    embedding = data.get("embedding", {})
    rerank = data.get("rerank", {})
    db_path = Path(os.environ.get("QANY_DB") or data.get("db_path") or default_db_path())
    config = Config(db_path=db_path.expanduser())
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
