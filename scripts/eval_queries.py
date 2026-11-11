"""Run datasets/queries.toml against the test corpus and report the hit rate per category.

Usage: uv run python scripts/eval_queries.py [--kind text|semantic|hybrid] [--top N] [--full] [-v]
       (semantic and hybrid run the local embedding model)

The corpus (datasets/corpus/, see scripts/fetch_dataset.py) is indexed into
datasets/index.sqlite, separate from the user's own index.
"""

from __future__ import annotations

import argparse
import sys
import tomllib
from collections import defaultdict
from pathlib import Path

from query_any.config import Config
from query_any.index import embed_pending, index_source
from query_any.search import search_hybrid, search_semantic, search_text
from query_any.store import Store

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "datasets" / "corpus"
QUERIES = ROOT / "datasets" / "queries.toml"
DB = ROOT / "datasets" / "index.sqlite"
SOURCE = "corpus"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kind", choices=["text", "semantic", "hybrid"], default="text")
    parser.add_argument("--top", type=int, default=5, help="results considered per query (default 5)")
    parser.add_argument("--full", action="store_true", help="re-extract every file before evaluating")
    parser.add_argument("-v", "--verbose", action="store_true", help="also list the hits")
    args = parser.parse_args()

    if not CORPUS.is_dir():
        print("corpus not found; run: uv run python scripts/fetch_dataset.py", file=sys.stderr)
        return 1

    config = Config(db_path=DB)
    store = Store(DB)
    if not any(s["name"] == SOURCE for s in store.list_sources()):
        store.add_source(SOURCE, str(CORPUS))
    source = next(s for s in store.list_sources() if s["name"] == SOURCE)
    report = index_source(store, source, config, full=args.full)
    print(
        f"index: {report.added} added, {report.updated} updated, {report.unchanged} unchanged, "
        f"{report.failed} failed ({report.elapsed_ms} ms)\n"
    )

    embedder = None
    if args.kind != "text":
        from query_any.providers.embedding import get_embedder

        embedder = get_embedder(config)
        embedded = embed_pending(store, embedder)
        print(f"embeddings: {embedded.embedded} added with {embedded.model} ({embedded.elapsed_ms} ms)\n")

    def run(query: str) -> dict:
        if args.kind == "text":
            return search_text(store, query, limit=args.top)
        search = search_semantic if args.kind == "semantic" else search_hybrid
        return search(store, embedder, query, limit=args.top)

    with QUERIES.open("rb") as f:
        queries = tomllib.load(f)["queries"]

    totals: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    lines: list[str] = []
    for entry in queries:
        results = run(entry["query"])["results"]
        names = [r["name"] for r in results]
        rank = next(
            (i for i, name in enumerate(names, start=1) if any(e in name for e in entry["expect"])),
            None,
        )
        totals[entry["category"]][1] += 1
        if rank:
            totals[entry["category"]][0] += 1
        if rank is None or args.verbose:
            mark = f"hit@{rank}" if rank else "MISS "
            got = ", ".join(names[:3]) or "(no results)"
            lines.append(f"  {mark} [{entry['category']}] {entry['query']}\n         -> {got}")
    store.close()

    print(f"{args.kind} search, hit rate in top {args.top}, by category:")
    for category, (hits, count) in totals.items():
        print(f"  {category:14} {hits:2}/{count}")
    hits = sum(h for h, _ in totals.values())
    print(f"  {'total':14} {hits:2}/{len(queries)}\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
