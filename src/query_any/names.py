"""File-name search over the registered sources, backed by the index's own name table."""

from __future__ import annotations

import os
import re
import time
from datetime import datetime

from .search import _MARK_CLOSE, _MARK_OPEN, parse_terms
from .store import Store


def rank(rows: list, terms: list[str]) -> list[tuple[float, object]]:
    """Score entries by how well the name matches; higher is better."""
    lowered_terms = [t.lower() for t in terms]
    scored = []
    for row in rows:
        name = row["name"].lower()
        stem = name.rsplit(".", 1)[0]
        score = 0.0
        for term in lowered_terms:
            if stem == term or name == term:
                score += 3
            elif name.startswith(term):
                score += 2
            elif term in name:
                score += 1
        # Among equal matches prefer short names.
        score += 1 / (1 + len(name))
        scored.append((score, row))
    scored.sort(key=lambda pair: (-pair[0], pair[1]["path"]))
    return scored


def _mark(name: str, terms: list[str]) -> str:
    pattern = "|".join(re.escape(t) for t in sorted(terms, key=len, reverse=True))
    return re.sub(pattern, lambda m: f"{_MARK_OPEN}{m.group(0)}{_MARK_CLOSE}", name, flags=re.IGNORECASE)


def search_names(
    store: Store,
    query: str,
    *,
    limit: int = 10,
    source: str | None = None,
    exts: list[str] | None = None,
    only_in: str | None = None,
) -> dict:
    """Find files and folders in the registered sources whose name contains every term."""
    started = time.perf_counter()
    terms = parse_terms(query)
    results = []
    if terms:
        wanted = {e.lower().lstrip(".") for e in exts} if exts else None
        seen: set[str] = set()
        for score, row in rank(store.find_names(terms, source=source, only_in=only_in), terms):
            path = row["path"]
            is_dir = bool(row["is_dir"])
            ext = "" if is_dir else os.path.splitext(path)[1].lstrip(".").lower()
            if wanted is not None and ext not in wanted:
                continue
            # A path can sit under two sources; and the index may be older than the disk.
            if path in seen or not os.path.exists(path):
                continue
            seen.add(path)
            results.append(
                {
                    "path": path,
                    "name": row["name"],
                    "ext": ext,
                    "source": row["source"],
                    "is_dir": is_dir,
                    "size": row["size"],
                    "modified": datetime.fromtimestamp(row["mtime"]).astimezone().isoformat(timespec="seconds"),
                    "score": round(score, 4),
                    "match": {"page": None, "line": None, "heading": None, "snippet": _mark(row["name"], terms)},
                }
            )
            if len(results) >= limit:
                break
    return {
        "query": query,
        "kind": "name",
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
        "results": results,
    }
