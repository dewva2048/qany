from __future__ import annotations

import re
import time
import unicodedata
from datetime import datetime

from .store import Store

# The trigram tokenizer cannot match terms shorter than this; those fall back to LIKE.
_MIN_FTS_CHARS = 3
_MARK_OPEN, _MARK_CLOSE = "<<", ">>"
_HEADING = re.compile(r"^#{1,6}\s+(.*\S)", re.MULTILINE)

_SELECT = """
SELECT c.id, c.text, c.page, c.line_start, c.heading,
       f.id AS file_id, f.extractor, f.path, f.name, f.ext, f.size, f.mtime_ns, s.name AS source,
       {score} AS score
FROM {tables}
JOIN files f ON f.id = c.file_id
JOIN sources s ON s.id = f.source_id
WHERE {where}
"""


def parse_terms(query: str) -> list[str]:
    seen: dict[str, None] = {}
    for term in unicodedata.normalize("NFC", query).split():
        seen.setdefault(term)
    return list(seen)


def _like(term: str) -> str:
    escaped = term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def _fts_query(terms: list[str], operator: str) -> str:
    return f" {operator} ".join('"' + t.replace('"', '""') + '"' for t in terms)


def _filters(source: str | None, exts: list[str] | None) -> tuple[list[str], list]:
    where, params = [], []
    if source:
        where.append("s.name = ?")
        params.append(source)
    if exts:
        where.append(f"f.ext IN ({','.join('?' * len(exts))})")
        params.extend(e.lower().lstrip(".") for e in exts)
    return where, params


def _fts_rows(store, long_terms, short_terms, operator, source, exts, limit):
    where = ["chunks_fts MATCH ?"]
    params: list = [_fts_query(long_terms, operator)]
    for term in short_terms:
        where.append("c.text LIKE ? ESCAPE '\\'")
        params.append(_like(term))
    extra_where, extra_params = _filters(source, exts)
    sql = _SELECT.format(
        score="-bm25(chunks_fts)",
        tables="chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid",
        where=" AND ".join(where + extra_where),
    )
    return store.db.execute(
        sql + " ORDER BY bm25(chunks_fts) LIMIT ?", params + extra_params + [limit]
    ).fetchall()


def _like_rows(store, terms, operator, source, exts, limit):
    matches = f" {operator} ".join(["c.text LIKE ? ESCAPE '\\'"] * len(terms))
    params: list = [_like(t) for t in terms]
    extra_where, extra_params = _filters(source, exts)
    sql = _SELECT.format(
        score="0.0", tables="chunks c", where=" AND ".join([f"({matches})"] + extra_where)
    )
    rows = store.db.execute(sql + " LIMIT ?", params + extra_params + [limit]).fetchall()

    def occurrences(row) -> float:
        text = row["text"].lower()
        return float(sum(text.count(t.lower()) for t in terms))

    scored = [(occurrences(r), r) for r in rows]
    scored.sort(key=lambda pair: -pair[0])
    return scored


def _snippet(text: str, terms: list[str], before: int = 40, after: int = 120) -> tuple[str, int]:
    """Return a marked excerpt around the first matching term and the match offset."""
    lowered = text.lower()
    positions = [p for p in (lowered.find(t.lower()) for t in terms) if p >= 0]
    position = min(positions) if positions else 0
    start = max(0, position - before)
    end = min(len(text), position + after)
    excerpt = re.sub(r"\s+", " ", text[start:end]).strip()
    pattern = "|".join(re.escape(t) for t in sorted(terms, key=len, reverse=True))
    if pattern:
        excerpt = re.sub(
            pattern, lambda m: f"{_MARK_OPEN}{m.group(0)}{_MARK_CLOSE}", excerpt, flags=re.IGNORECASE
        )
    return ("…" if start > 0 else "") + excerpt + ("…" if end < len(text) else ""), position


def _result(row, score: float, terms: list[str]) -> dict:
    snippet, position = _snippet(row["text"], terms)
    line = row["line_start"] + row["text"].count("\n", 0, position)
    heading = row["heading"]
    if not row["extractor"].startswith("text@"):
        # The chunk's heading is the one in effect at its start; prefer a later one above the match.
        inner = _HEADING.findall(row["text"][:position])
        if inner:
            heading = inner[-1]
    return {
        "path": row["path"],
        "name": row["name"],
        "ext": row["ext"],
        "source": row["source"],
        "is_dir": False,
        "size": row["size"],
        "modified": datetime.fromtimestamp(row["mtime_ns"] / 1e9).astimezone().isoformat(timespec="seconds"),
        "score": round(score, 4),
        "match": {
            "page": row["page"],
            "line": line,
            "heading": heading,
            "snippet": snippet,
        },
    }


def search_text(
    store: Store,
    query: str,
    *,
    limit: int = 10,
    source: str | None = None,
    exts: list[str] | None = None,
) -> dict:
    """Full-text search. Returns one result per file, using its best-scoring chunk."""
    started = time.perf_counter()
    terms = parse_terms(query)
    long_terms = [t for t in terms if len(t) >= _MIN_FTS_CHARS]
    short_terms = [t for t in terms if len(t) < _MIN_FTS_CHARS]
    fetch = limit * 8

    scored: list[tuple[float, object]] = []
    if long_terms:
        rows = _fts_rows(store, long_terms, short_terms, "AND", source, exts, fetch)
        scored = [(r["score"], r) for r in rows]
    elif short_terms:
        scored = _like_rows(store, short_terms, "AND", source, exts, fetch * 4)

    results: dict[int, dict] = {}
    for score, row in scored:
        if row["file_id"] not in results:
            results[row["file_id"]] = _result(row, score, terms)

    # All terms must share a chunk above; when that finds too little, accept any term.
    if len(results) < limit and len(terms) > 1:
        loose: list[tuple[float, object]] = []
        if long_terms:
            rows = _fts_rows(store, long_terms, [], "OR", source, exts, fetch)
            loose += [(r["score"], r) for r in rows]
        if short_terms:
            loose += _like_rows(store, short_terms, "OR", source, exts, fetch * 4)
        for score, row in loose:
            if row["file_id"] not in results:
                results[row["file_id"]] = _result(row, score, terms)

    return {
        "query": query,
        "kind": "text",
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
        "results": list(results.values())[:limit],
    }


# sqlite-vec rejects a k above 4096 in a KNN query.
_MAX_NEIGHBORS = 4096


class NoVectors(Exception):
    """Semantic search was requested but the index holds no usable vectors."""


def search_semantic(
    store: Store,
    embedder,
    query: str,
    *,
    limit: int = 10,
    source: str | None = None,
    exts: list[str] | None = None,
) -> dict:
    """Search by meaning. Returns one result per file, using its nearest chunk;
    the score is the cosine similarity between the query and that chunk."""
    started = time.perf_counter()
    stored = store.vector_model()
    if stored is None or store.vector_counts()[0] == 0:
        raise NoVectors("no embeddings in the index; run `qany index`")
    if stored != (embedder.name, embedder.dimensions):
        raise NoVectors(
            f"the index was embedded with {stored[0]}, not {embedder.name}; run `qany index` to re-embed"
        )

    results: dict[int, dict] = {}
    terms = parse_terms(query)
    if terms:
        vector = embedder.embed_query(query)
        extra_where, extra_params = _filters(source, exts)
        total = store.vector_counts()[0]
        k = limit * 8
        # The nearest chunks can all belong to a few long files, and filters are applied
        # after the lookup, so widen the lookup until enough distinct files are found.
        while True:
            k = min(k, total, _MAX_NEIGHBORS)
            nearest = store.nearest_chunks(vector, k)
            distances = dict(nearest)
            ids = ",".join(str(chunk_id) for chunk_id, _ in nearest)
            sql = _SELECT.format(
                score="0.0",
                tables="chunks c",
                where=" AND ".join([f"c.id IN ({ids or 'NULL'})"] + extra_where),
            )
            rows = sorted(store.db.execute(sql, extra_params), key=lambda r: distances[r["id"]])
            results.clear()
            for row in rows:
                if row["file_id"] not in results:
                    results[row["file_id"]] = _result(row, 1 - distances[row["id"]], terms)
                if len(results) >= limit:
                    break
            if len(results) >= limit or k >= min(total, _MAX_NEIGHBORS):
                break
            k *= 4

    return {
        "query": query,
        "kind": "semantic",
        "model": embedder.name,
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
        "results": list(results.values()),
    }


# Reciprocal rank fusion constant; 60 is the value from the original paper and common practice.
_RRF_K = 60
# How many files each search contributes to the fusion.
_FUSION_DEPTH = 30


def search_hybrid(
    store: Store,
    embedder,
    query: str,
    *,
    limit: int = 10,
    source: str | None = None,
    exts: list[str] | None = None,
) -> dict:
    """Fuse full-text and semantic results with reciprocal rank fusion.

    The score is the fused value; `ranks` records where each search placed the file.
    """
    started = time.perf_counter()
    text = search_text(store, query, limit=_FUSION_DEPTH, source=source, exts=exts)["results"]
    semantic = search_semantic(
        store, embedder, query, limit=_FUSION_DEPTH, source=source, exts=exts
    )["results"]

    fused: dict[str, dict] = {}
    for kind, ranking in (("text", text), ("semantic", semantic)):
        for rank, result in enumerate(ranking, start=1):
            # The full-text result comes first, so its highlighted snippet is the one kept.
            entry = fused.setdefault(result["path"], {**result, "score": 0.0, "ranks": {}})
            entry["score"] += 1 / (_RRF_K + rank)
            entry["ranks"][kind] = rank
    results = sorted(fused.values(), key=lambda r: -r["score"])[:limit]
    for result in results:
        result["score"] = round(result["score"], 4)

    return {
        "query": query,
        "kind": "hybrid",
        "model": embedder.name,
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
        "results": results,
    }


def get_text(
    store: Store,
    path: str,
    *,
    page: int | None = None,
    lines: tuple[int, int] | None = None,
) -> dict | None:
    """Return the extracted text of an indexed file, optionally one page or a line range."""
    row = store.get_file(path)
    if row is None:
        return None
    chunks = store.file_chunks(row["id"])
    if page is not None:
        chunks = [c for c in chunks if c["page"] == page]

    # Rebuild (page, line number, text) entries; a line split across chunks is rejoined.
    entries: list[list] = []
    for chunk in chunks:
        for offset, line in enumerate(chunk["text"].split("\n")):
            number = chunk["line_start"] + offset
            if entries and entries[-1][0] == chunk["page"] and entries[-1][1] == number:
                entries[-1][2] += line
            else:
                entries.append([chunk["page"], number, line])
    if lines is not None:
        start, end = lines
        entries = [e for e in entries if start <= e[1] <= end]

    parts: list[str] = []
    for index, (entry_page, _, line) in enumerate(entries):
        if index:
            parts.append("\n\n" if entry_page != entries[index - 1][0] else "\n")
        parts.append(line)
    text = "".join(parts)

    return {
        "path": row["path"],
        "name": row["name"],
        "status": row["status"],
        "error": row["error"],
        "pages": sorted({c["page"] for c in store.file_chunks(row["id"]) if c["page"] is not None}),
        "text": text,
    }
