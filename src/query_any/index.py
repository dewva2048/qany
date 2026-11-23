from __future__ import annotations

import hashlib
import time
import unicodedata
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from . import system
from .chunk import chunk_extraction
from .providers.onnx import converted
from .config import Config
from .extract import ExtractionError, extractor_for
from .scan import iter_entries
from .store import Store

_COMMIT_EVERY = 100


@dataclass
class IndexReport:
    source: str
    added: int = 0
    updated: int = 0
    unchanged: int = 0
    removed: int = 0
    failed: int = 0
    empty: int = 0
    too_large: int = 0
    names: int = 0
    elapsed_ms: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class EmbedReport:
    model: str
    embedded: int = 0
    reset: bool = False
    elapsed_ms: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def embedding_text(name: str, heading: str | None, text: str) -> str:
    """The text embedded for a chunk: the chunk prefixed with its file name and heading.

    A chunk cut out of a document rarely says what the document is, so this context
    is what lets a query about the document as a whole find it.
    """
    context = name + (f" / {heading}" if heading else "")
    return f"{context}\n{text}"


def embed_pending(
    store: Store,
    embedder,
    *,
    batch: int = 64,
    progress: Callable[[int, int], None] | None = None,
) -> EmbedReport:
    """Embed every chunk that has no vector yet."""
    started = time.perf_counter()
    report = EmbedReport(model=embedder.name)
    report.reset = store.init_vectors(embedder.name, embedder.dimensions)
    total = store.vector_counts()[1]
    if hasattr(embedder, "for_bulk"):
        embedder = embedder.for_bulk(total)
    while rows := store.pending_vectors(batch):
        vectors = embedder.embed_documents(
            [embedding_text(r["name"], r["heading"], r["text"]) for r in rows]
        )
        store.add_vectors(list(zip((r["id"] for r in rows), vectors)))
        store.commit()
        report.embedded += len(rows)
        if progress:
            progress(report.embedded, total)
    report.elapsed_ms = round((time.perf_counter() - started) * 1000)
    return report


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def index_source(
    store: Store,
    source,
    config: Config,
    *,
    full: bool = False,
    progress: Callable[[Path], None] | None = None,
) -> IndexReport:
    started = time.perf_counter()
    report = IndexReport(source=source["name"])
    root = Path(source["path"])
    known = store.file_paths(source["id"])
    seen: set[str] = set()
    pending = 0
    names_only = source["mode"] == "names"
    names: list[tuple[str, str, bool, int, float]] = []
    scan_config = config
    if names_only and (extra := system.home_excludes(root)):
        scan_config = replace(config, excludes=[*config.excludes, *extra])

    for path, entry in iter_entries(root, scan_config):
        is_dir = entry.is_dir(follow_symlinks=False)
        try:
            stat = entry.stat(follow_symlinks=False)
        except OSError:
            continue
        names.append(
            (
                unicodedata.normalize("NFC", entry.name),
                str(path),
                is_dir,
                0 if is_dir else stat.st_size,
                stat.st_mtime,
            )
        )
        if is_dir or names_only:
            continue
        ext = path.suffix.lstrip(".").lower()
        found = extractor_for(ext)
        if found is None:
            continue
        extractor_name, extract = found
        if stat.st_size > config.max_file_bytes:
            report.too_large += 1
            continue

        key = str(path)
        seen.add(key)
        row = store.get_file(key)
        # A file indexed by another extractor version is extracted again even if unchanged.
        reusable = row is not None and not full and row["extractor"] == extractor_name
        if reusable and row["size"] == stat.st_size and row["mtime_ns"] == stat.st_mtime_ns:
            report.unchanged += 1
            continue

        if progress:
            progress(path)
        try:
            digest = _hash_file(path)
        except OSError:
            continue
        if reusable and row["hash"] == digest and row["status"] != "failed":
            store.touch_file(row["id"], stat.st_size, stat.st_mtime_ns)
            report.unchanged += 1
            continue

        chunks = []
        error = None
        try:
            chunks = chunk_extraction(extract(path), config.chunk_max_chars)
            status = "ok" if chunks else "empty"
        except ExtractionError as e:
            status = "failed"
            error = str(e)

        store.replace_file(
            source_id=source["id"],
            path=key,
            name=unicodedata.normalize("NFC", path.name),
            ext=ext,
            size=stat.st_size,
            mtime_ns=stat.st_mtime_ns,
            hash=digest,
            status=status,
            extractor=extractor_name,
            error=error,
            chunks=chunks,
        )
        if status == "failed":
            report.failed += 1
        elif status == "empty":
            report.empty += 1
        if row:
            report.updated += 1
        else:
            report.added += 1

        pending += 1
        if pending >= _COMMIT_EVERY:
            store.commit()
            pending = 0

    for path in known - seen:
        store.delete_file(path)
        report.removed += 1

    store.replace_names(source["id"], names)
    report.names = len(names)
    store.commit()
    if report.updated or report.removed:
        store.compact()
    report.elapsed_ms = round((time.perf_counter() - started) * 1000)
    return report


def describe_index(store: Store, config: Config) -> dict:
    """Where the index is, what it covers, and how much of it is embedded."""
    stored = store.vector_model()
    embedded, pending = store.vector_counts()
    return {
        "db_path": str(config.db_path),
        "db_bytes": config.db_path.stat().st_size if config.db_path.exists() else 0,
        "sources": [
            {"name": s["name"], "path": s["path"], "mode": s["mode"], "files": s["file_count"]}
            for s in store.list_sources()
        ],
        **store.stats(),
        "embedding": {
            "model": stored[0] if stored else None,
            "configured_model": config.embedding_model,
            "embedded": embedded,
            "pending": pending,
            "provider": config.embedding_provider,
            "onnx": converted(config.embedding_model),
        },
        "rerank": {
            "model": config.rerank_model,
            "provider": config.rerank_provider,
            "onnx": converted(config.rerank_model),
        },
        "failed": [{"path": f["path"], "error": f["error"]} for f in store.failed_files()],
    }
