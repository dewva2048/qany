from __future__ import annotations

import hashlib
import time
import unicodedata
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from .chunk import chunk_extraction
from .config import Config
from .extract import ExtractionError, extractor_for
from .scan import iter_files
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
    elapsed_ms: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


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

    for path in iter_files(root, config):
        ext = path.suffix.lstrip(".").lower()
        found = extractor_for(ext)
        if found is None:
            continue
        extractor_name, extract = found
        try:
            stat = path.stat()
        except OSError:
            continue
        if stat.st_size > config.max_file_bytes:
            report.too_large += 1
            continue

        key = str(path)
        seen.add(key)
        row = store.get_file(key)
        if row and not full and row["size"] == stat.st_size and row["mtime_ns"] == stat.st_mtime_ns:
            report.unchanged += 1
            continue

        if progress:
            progress(path)
        try:
            digest = _hash_file(path)
        except OSError:
            continue
        if row and not full and row["hash"] == digest and row["status"] != "failed":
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

    store.commit()
    report.elapsed_ms = round((time.perf_counter() - started) * 1000)
    return report
