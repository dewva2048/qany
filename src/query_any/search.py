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


def _is_short_word(term: str) -> bool:
    """Short alphanumeric terms such as "AI" or "Go", which must not match inside other words."""
    return len(term) < _MIN_FTS_CHARS and term.isascii() and term.isalnum()


def _term_pattern(term: str) -> str:
    escaped = re.escape(term)
    return rf"(?<![A-Za-z0-9]){escaped}(?![A-Za-z0-9])" if _is_short_word(term) else escaped



def _short_term_clause(term: str) -> tuple[str, str]:
    """SQL condition and parameter that match a term too short for the trigram index."""
    if _is_short_word(term):
        return "qany_has_word(c.text, ?)", term
    return "c.text LIKE ? ESCAPE '\\'", _like(term)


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
        clause, param = _short_term_clause(term)
        where.append(clause)
        params.append(param)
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
    clauses = [_short_term_clause(t) for t in terms]
    matches = f" {operator} ".join(clause for clause, _ in clauses)
    params: list = [param for _, param in clauses]
    extra_where, extra_params = _filters(source, exts)
    sql = _SELECT.format(
        score="0.0", tables="chunks c", where=" AND ".join([f"({matches})"] + extra_where)
    )
    rows = store.db.execute(sql + " LIMIT ?", params + extra_params + [limit]).fetchall()

    def occurrences(row) -> float:
        return float(sum(len(re.findall(_term_pattern(t), row["text"], re.IGNORECASE)) for t in terms))

    scored = [(occurrences(r), r) for r in rows]
    scored.sort(key=lambda pair: -pair[0])
    return scored


def _snippet(text: str, terms: list[str], before: int = 40, after: int = 120) -> tuple[str, int]:
    """Return a marked excerpt around the first matching term and the match offset."""
    found = (re.search(_term_pattern(t), text, re.IGNORECASE) for t in terms)
    positions = [m.start() for m in found if m]
    position = min(positions) if positions else 0
    start = max(0, position - before)
    end = min(len(text), position + after)
    excerpt = re.sub(r"\s+", " ", text[start:end]).strip()
    pattern = "|".join(_term_pattern(t) for t in sorted(terms, key=len, reverse=True))
    if pattern:
        excerpt = re.sub(
            pattern, lambda m: f"{_MARK_OPEN}{m.group(0)}{_MARK_CLOSE}", excerpt, flags=re.IGNORECASE
        )
    return ("…" if start > 0 else "") + excerpt + ("…" if end < len(text) else ""), position


def _result(row, score: float, terms: list[str], level: str | None = None) -> dict:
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
        "level": level,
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
    """Full-text search. Returns one result per file, using its best-scoring chunk.

    Results come in three levels, strongest first, and each carries its `level`:
    "phrase" (the whole query appears as written), "all" (every term is in one chunk),
    and "any" (only some terms are), which is used only to fill up the result list.
    """
    started = time.perf_counter()
    terms = parse_terms(query)
    long_terms = [t for t in terms if len(t) >= _MIN_FTS_CHARS]
    short_terms = [t for t in terms if len(t) < _MIN_FTS_CHARS]
    fetch = limit * 8
    results: dict[int, dict] = {}

    def collect(scored, level: str) -> None:
        for score, row in scored:
            if row["file_id"] not in results:
                results[row["file_id"]] = _result(row, score, terms, level)

    if len(terms) > 1:
        phrase = " ".join(terms)
        rows = _fts_rows(store, [phrase], [], "AND", source, exts, fetch)
        collect([(r["score"], r) for r in rows], "phrase")

    if long_terms:
        rows = _fts_rows(store, long_terms, short_terms, "AND", source, exts, fetch)
        collect([(r["score"], r) for r in rows], "all")
    elif short_terms:
        collect(_like_rows(store, short_terms, "AND", source, exts, fetch * 4), "all")

    if len(results) < limit and len(terms) > 1:
        loose: list[tuple[float, object]] = []
        if long_terms:
            rows = _fts_rows(store, long_terms, [], "OR", source, exts, fetch)
            loose += [(r["score"], r) for r in rows]
        if short_terms:
            loose += _like_rows(store, short_terms, "OR", source, exts, fetch * 4)
        collect(loose, "any")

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
                    results[row["file_id"]] = _result(row, 1 - distances[row["id"]], terms, "semantic")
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
# Weight of each ranking in the fusion. A file matching the query as a phrase is counted in
# both "phrase" and "text". Files that match only some of the terms ("any") are left out:
# for a query written as a sentence they are mostly noise and would outvote semantic search.
_FUSION_WEIGHTS = {"phrase": 1.0, "text": 1.0, "semantic": 1.0, "any": 0.0}


def search_hybrid(
    store: Store,
    embedder,
    query: str,
    *,
    limit: int = 10,
    source: str | None = None,
    exts: list[str] | None = None,
    reranker=None,
    rerank_depth: int = 10,
) -> dict:
    """Fuse full-text and semantic results with reciprocal rank fusion.

    The score is the fused value; `ranks` records where each ranking placed the file.
    With a `reranker` (the deep mode), the top `rerank_depth` results are also scored
    against the query by that model and reordered; see `_rerank`.
    """
    started = time.perf_counter()
    text = search_text(store, query, limit=_FUSION_DEPTH, source=source, exts=exts)["results"]
    semantic = search_semantic(
        store, embedder, query, limit=_FUSION_DEPTH, source=source, exts=exts
    )["results"]

    rankings = {
        "phrase": [r for r in text if r["level"] == "phrase"],
        "text": [r for r in text if r["level"] in ("phrase", "all")],
        "semantic": semantic,
        "any": [r for r in text if r["level"] == "any"],
    }
    fused: dict[str, dict] = {}
    for kind, ranking in rankings.items():
        weight = _FUSION_WEIGHTS[kind]
        if not weight:
            continue
        for rank, result in enumerate(ranking, start=1):
            # Full-text rankings come first, so their highlighted snippet is the one kept.
            entry = fused.setdefault(result["path"], {**result, "score": 0.0, "ranks": {}})
            entry["score"] += weight / (_RRF_K + rank)
            entry["ranks"][kind] = rank
    results = sorted(fused.values(), key=lambda r: -r["score"])
    if reranker is not None:
        results = _rerank(store, reranker, query, results, rerank_depth)
    results = results[:limit]
    for result in results:
        result["score"] = round(result["score"], 4)

    return {
        "query": query,
        "kind": "hybrid",
        "model": embedder.name,
        "reranker": reranker.name if reranker is not None else None,
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
        "results": results,
    }


def _rerank(store: Store, reranker, query: str, results: list[dict], depth: int) -> list[dict]:
    """Reorder the first `depth` results using a model that reads the query and the matched
    passage together.

    The new order fuses the position the model gives with the position the result already
    had, which in evaluation was steadier than the model's order alone. Results beyond
    `depth` keep their place. `score` stays the hybrid score; `ranks["rerank"]` records the
    model's position.
    """
    head = results[:depth]
    passages = []
    for result in head:
        match = result["match"]
        chunk = store.chunk_at(result["path"], match["line"], match["page"])
        context = result["name"] + (f" / {match['heading']}" if match["heading"] else "")
        passages.append(f"{context}\n{chunk['text'] if chunk else match['snippet']}")
    scores = reranker.score(query, passages)
    by_model = sorted(range(len(head)), key=lambda i: -scores[i])
    fused = [1 / (_RRF_K + position) for position in range(1, len(head) + 1)]
    for position, index in enumerate(by_model, start=1):
        head[index]["ranks"]["rerank"] = position
        fused[index] += 1 / (_RRF_K + position)
    order = sorted(range(len(head)), key=lambda i: -fused[i])
    return [head[i] for i in order] + results[depth:]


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
