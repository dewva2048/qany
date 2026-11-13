"""Compare embedding models on the test corpus (experiment, not part of the product).

Usage: uv run python scripts/compare_embeddings.py MODEL [MODEL ...] [--no-context]

For each model, embeds every chunk in datasets/index.sqlite and every query in
datasets/queries.toml, then reports per category how often the expected file is ranked
first, how often it is in the top 5, and the mean reciprocal rank, for semantic search
alone and for semantic + full-text fused with reciprocal rank fusion.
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
FUSION_DEPTH = 30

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


def rank_of(names: list[str], expect: list[str]) -> int | None:
    """1-based position of the first expected file within the top results, if any."""
    return next((i for i, n in enumerate(names[:TOP], start=1) if any(e in n for e in expect)), None)


def summarize(ranks: dict[str, list[int | None]]) -> dict:
    """Per category and overall: ranked first, in the top results, mean reciprocal rank."""
    groups = dict(ranks)
    groups["total"] = [r for values in ranks.values() for r in values]
    return {
        name: {
            "first": f"{sum(r == 1 for r in values)}/{len(values)}",
            "top": f"{sum(r is not None for r in values)}/{len(values)}",
            "mrr": round(sum(1 / r for r in values if r) / len(values), 3),
        }
        for name, values in groups.items()
    }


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
    # The same full-text rankings the product fuses: files matching the whole query as a
    # phrase, and files matching every term. Files matching only some terms are left out.
    text_rankings = []
    for q in queries:
        results = search_text(store, q["query"], limit=FUSION_DEPTH)["results"]
        text_rankings.append(
            (
                [r["name"] for r in results if r["level"] == "phrase"],
                [r["name"] for r in results if r["level"] in ("phrase", "all")],
            )
        )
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

        semantic_ranks: dict[str, list] = defaultdict(list)
        hybrid_ranks: dict[str, list] = defaultdict(list)
        for index, query in enumerate(queries):
            scores = docs @ query_vectors[index]
            semantic: list[str] = []
            for chunk in np.argsort(-scores):
                if file_names[chunk] not in semantic:
                    semantic.append(file_names[chunk])
                    if len(semantic) >= FUSION_DEPTH:
                        break
            fused: dict[str, float] = defaultdict(float)
            for ranking in (*text_rankings[index], semantic):
                for rank, name in enumerate(ranking, start=1):
                    fused[name] += 1 / (RRF_K + rank)
            hybrid = sorted(fused, key=lambda name: -fused[name])

            semantic_ranks[query["category"]].append(rank_of(semantic, query["expect"]))
            hybrid_ranks[query["category"]].append(rank_of(hybrid, query["expect"]))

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
                    "semantic": summarize(semantic_ranks),
                    "hybrid": summarize(hybrid_ranks),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        del model, docs


if __name__ == "__main__":
    main()
