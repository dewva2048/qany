"""Run datasets/queries.toml against the test corpus and report the hit rate per category.

Usage: uv run python scripts/eval_queries.py [--top N] [--full] [-v]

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
from query_any.index import index_source
from query_any.search import search_text
from query_any.store import Store

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "datasets" / "corpus"
QUERIES = ROOT / "datasets" / "queries.toml"
DB = ROOT / "datasets" / "index.sqlite"
SOURCE = "corpus"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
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

    with QUERIES.open("rb") as f:
        queries = tomllib.load(f)["queries"]

    totals: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    lines: list[str] = []
    for entry in queries:
        results = search_text(store, entry["query"], limit=args.top)["results"]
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

    print(f"hit rate in top {args.top}, by category:")
    for category, (hits, count) in totals.items():
        print(f"  {category:14} {hits:2}/{count}")
    hits = sum(h for h, _ in totals.values())
    print(f"  {'total':14} {hits:2}/{len(queries)}\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
