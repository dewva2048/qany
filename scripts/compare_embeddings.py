"""Compare embedding models on the test corpus (experiment, not part of the product).

Usage: uv run python scripts/compare_embeddings.py MODEL [MODEL ...] [--no-context]

For each model, embeds every chunk in datasets/index.sqlite and every query in
datasets/queries.toml, then reports the hit rate in the top 5 files per category for
semantic search alone and for semantic + full-text fused with reciprocal rank fusion.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import time
import tomllib
from collections import defaultdict
from pathlib import Path

import numpy as np

from query_any.search import search_text
from query_any.store import Store

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "datasets" / "index.sqlite"
QUERIES = ROOT / "datasets" / "queries.toml"
TOP = 5
RRF_K = 60

# (query prefix, document prefix) each model family was trained with.
PREFIXES = {
    "cl-nagoya/ruri-v3": ("検索クエリ: ", "検索文書: "),
    "intfloat/multilingual-e5": ("query: ", "passage: "),
    "Qwen/Qwen3-Embedding": (
        "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:",
        "",
    ),
}


def prefixes_for(model: str) -> tuple[str, str]:
    for family, pair in PREFIXES.items():
        if model.startswith(family):
            return pair
    return "", ""


def hit(names: list[str], expect: list[str]) -> bool:
    return any(e in name for name in names[:TOP] for e in expect)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+")
    parser.add_argument("--no-context", action="store_true", help="embed chunk text without file name and heading")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()

    from sentence_transformers import SentenceTransformer

    db = sqlite3.connect(DB)
    rows = db.execute(
        "SELECT c.text, c.heading, f.name FROM chunks c JOIN files f ON f.id = c.file_id ORDER BY c.id"
    ).fetchall()
    file_names = [r[2] for r in rows]
    with QUERIES.open("rb") as f:
        queries = tomllib.load(f)["queries"]

    store = Store(DB)
    text_rankings = [
        [r["name"] for r in search_text(store, q["query"], limit=20)["results"]] for q in queries
    ]
    store.close()

    for model_name in args.models:
        query_prefix, doc_prefix = prefixes_for(model_name)
        started = time.perf_counter()
        model = SentenceTransformer(model_name)
        model.max_seq_length = min(model.max_seq_length or args.max_tokens, args.max_tokens)
        load_seconds = time.perf_counter() - started

        def document(text: str, heading: str | None, name: str) -> str:
            if args.no_context:
                return doc_prefix + text
            context = name + (f" / {heading}" if heading else "")
            return f"{doc_prefix}{context}\n{text}"

        started = time.perf_counter()
        docs = model.encode(
            [document(*r) for r in rows], batch_size=args.batch, normalize_embeddings=True
        )
        embed_seconds = time.perf_counter() - started
        started = time.perf_counter()
        query_vectors = model.encode(
            [query_prefix + q["query"] for q in queries], batch_size=args.batch, normalize_embeddings=True
        )
        query_ms = (time.perf_counter() - started) * 1000 / len(queries)

        totals = defaultdict(lambda: [0, 0, 0])  # category -> [semantic hits, hybrid hits, count]
        misses = []
        for index, query in enumerate(queries):
            scores = docs @ query_vectors[index]
            semantic: list[str] = []
            for chunk in np.argsort(-scores):
                if file_names[chunk] not in semantic:
                    semantic.append(file_names[chunk])
                    if len(semantic) >= 20:
                        break
            fused: dict[str, float] = defaultdict(float)
            for ranking in (semantic, text_rankings[index]):
                for rank, name in enumerate(ranking, start=1):
                    fused[name] += 1 / (RRF_K + rank)
            hybrid = sorted(fused, key=lambda name: -fused[name])

            entry = totals[query["category"]]
            entry[2] += 1
            entry[0] += hit(semantic, query["expect"])
            entry[1] += hit(hybrid, query["expect"])
            if not hit(hybrid, query["expect"]):
                misses.append({"query": query["query"], "got": hybrid[:3]})

        print(
            json.dumps(
                {
                    "model": model_name,
                    "context": not args.no_context,
                    "dimensions": int(docs.shape[1]),
                    "load_seconds": round(load_seconds, 1),
                    "embed_seconds": round(embed_seconds, 1),
                    "chunks_per_second": round(len(rows) / embed_seconds, 1),
                    "query_ms": round(query_ms, 1),
                    "semantic": {c: f"{v[0]}/{v[2]}" for c, v in totals.items()},
                    "hybrid": {c: f"{v[1]}/{v[2]}" for c, v in totals.items()},
                    "semantic_total": sum(v[0] for v in totals.values()),
                    "hybrid_total": sum(v[1] for v in totals.values()),
                    "hybrid_misses": misses,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        del model, docs


if __name__ == "__main__":
    main()
