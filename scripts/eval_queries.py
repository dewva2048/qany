"""Run datasets/queries.toml against the test corpus and report, per category, how often
the expected file is ranked first, how often it is in the top N, and the mean reciprocal rank.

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
MANIFEST = ROOT / "datasets" / "manifest.toml"
DB = ROOT / "datasets" / "index.sqlite"
SOURCE = "corpus"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kind", choices=["text", "semantic", "hybrid"], default="text")
    parser.add_argument("--deep", action="store_true", help="hybrid search with reranking")
    parser.add_argument(
        "--provider", choices=["auto", "local", "onnx"], default="auto", help="model runtime (default auto)"
    )
    parser.add_argument("--top", type=int, default=5, help="results considered per query (default 5)")
    parser.add_argument("--full", action="store_true", help="re-extract every file before evaluating")
    parser.add_argument("-v", "--verbose", action="store_true", help="also list the hits")
    args = parser.parse_args()

    if not CORPUS.is_dir():
        print("corpus not found; run: uv run python scripts/fetch_dataset.py", file=sys.stderr)
        return 1

    config = Config(db_path=DB, embedding_provider=args.provider, rerank_provider=args.provider)
    store = Store(DB)
    if not any(s["name"] == SOURCE for s in store.list_sources()):
        store.add_source(SOURCE, str(CORPUS))
    source = next(s for s in store.list_sources() if s["name"] == SOURCE)
    report = index_source(store, source, config, full=args.full)
    print(
        f"index: {report.added} added, {report.updated} updated, {report.unchanged} unchanged, "
        f"{report.failed} failed ({report.elapsed_ms} ms)\n"
    )

    if args.deep:
        args.kind = "hybrid"
    embedder = None
    if args.kind != "text":
        from query_any.providers.embedding import get_embedder

        embedder = get_embedder(config)
        embedded = embed_pending(store, embedder)
        print(f"embeddings: {embedded.embedded} added with {embedded.model} ({embedded.elapsed_ms} ms)\n")
    reranker = None
    if args.deep:
        from query_any.providers.rerank import get_reranker

        reranker = get_reranker(config)

    def run(query: str) -> dict:
        if args.kind == "text":
            return search_text(store, query, limit=args.top)
        if args.kind == "semantic":
            return search_semantic(store, embedder, query, limit=args.top)
        return search_hybrid(
            store, embedder, query, limit=args.top, reranker=reranker, rerank_depth=config.rerank_depth
        )

    with QUERIES.open("rb") as f:
        queries = tomllib.load(f)["queries"]
    with MANIFEST.open("rb") as f:
        opaque = {Path(e["path"]).name for e in tomllib.load(f)["files"] if e.get("opaque")}

    # group -> [hits at 1, hits in top N, sum of reciprocal ranks, count]
    totals: dict[str, list[float]] = defaultdict(lambda: [0, 0, 0.0, 0])
    lines: list[str] = []
    times: list[float] = []
    for entry in queries:
        data = run(entry["query"])
        times.append(data["elapsed_ms"])
        results = data["results"]
        names = [r["name"] for r in results]
        rank = next(
            (i for i, name in enumerate(names, start=1) if any(e in name for e in entry["expect"])),
            None,
        )
        groups = [entry["category"], "total"]
        # Queries whose every acceptable answer is a file with an uninformative name.
        if all(any(e in name for name in opaque) for e in entry["expect"]):
            groups.append("opaque names")
        for group in groups:
            totals[group][3] += 1
            if rank:
                totals[group][0] += rank == 1
                totals[group][1] += 1
                totals[group][2] += 1 / rank
        if rank is None or args.verbose:
            mark = f"hit@{rank}" if rank else "MISS "
            got = ", ".join(names[:3]) or "(no results)"
            lines.append(f"  {mark} [{entry['category']}] {entry['query']}\n         -> {got}")
    store.close()

    label = f"{args.kind} search" + (" with reranking" if args.deep else "")
    print(f"{label} over {len(queries)} queries (median {sorted(times)[len(times) // 2]:.0f} ms per query)")
    print(f"  {'':14} {'1st':>8} {'top ' + str(args.top):>8} {'MRR':>6}")
    order = [g for g in totals if g not in ("total", "opaque names")] + ["opaque names", "total"]
    for group in order:
        first, hits, reciprocal, count = totals[group]
        if group == "opaque names":
            print("  " + "-" * 38)
        print(
            f"  {group:14} {f'{int(first)}/{count}':>8} {f'{int(hits)}/{count}':>8} {reciprocal / count:>6.3f}"
        )
    print()
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
