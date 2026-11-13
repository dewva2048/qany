from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

from . import __version__
from .config import load_config
from .store import Store


def _print_json(data) -> None:
    json.dump(data, sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")


def _fail(message: str) -> int:
    print(f"qany: {message}", file=sys.stderr)
    return 1


def _short_path(path: str) -> str:
    home = str(Path.home())
    return "~" + path[len(home) :] if path.startswith(home + "/") else path


def _human_size(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.0f}{unit}" if unit == "B" else f"{value:.1f}{unit}"
        value /= 1024
    return f"{size}B"


def _highlight(snippet: str) -> str:
    if sys.stdout.isatty():
        return snippet.replace("<<", "\033[1;33m").replace(">>", "\033[0m")
    return snippet


def cmd_source_add(args, store: Store, config) -> int:
    path = Path(args.dir).expanduser().resolve()
    if not path.is_dir():
        return _fail(f"not a directory: {path}")
    name = args.name or path.name
    mode = "names" if args.names_only else "content"
    try:
        store.add_source(name, str(path), mode)
    except sqlite3.IntegrityError:
        return _fail(f"source name or path already registered: {name} ({path}); use --name to rename")
    if args.json:
        _print_json({"name": name, "path": str(path), "mode": mode})
    else:
        print(f"added source '{name}': {path}\nrun `qany index` to index it")
    return 0


def cmd_source_list(args, store: Store, config) -> int:
    sources = [
        {"name": s["name"], "path": s["path"], "mode": s["mode"], "files": s["file_count"]}
        for s in store.list_sources()
    ]
    if args.json:
        _print_json({"sources": sources})
    elif not sources:
        print("no sources registered; add one with `qany source add <dir>`")
    else:
        for s in sources:
            print(f"{s['name']}\t{_source_summary(s)}\t{_short_path(s['path'])}")
    return 0


def _source_summary(source: dict) -> str:
    return "names only" if source["mode"] == "names" else f"{source['files']} files"


def cmd_source_remove(args, store: Store, config) -> int:
    target = args.name
    as_path = str(Path(target).expanduser().resolve())
    if not (store.remove_source(target) or store.remove_source(as_path)):
        return _fail(f"no such source: {target}")
    if args.json:
        _print_json({"removed": target})
    else:
        print(f"removed source '{target}' and its index entries")
    return 0


def cmd_index(args, store: Store, config) -> int:
    from .index import index_source

    sources = store.list_sources()
    if args.source:
        sources = [s for s in sources if s["name"] == args.source]
        if not sources:
            return _fail(f"no such source: {args.source}")
    if not sources:
        return _fail("no sources registered; add one with `qany source add <dir>`")

    show_progress = not args.json and sys.stderr.isatty()

    def progress(path: Path) -> None:
        sys.stderr.write(f"\r\033[K  {_short_path(str(path))[-100:]}")
        sys.stderr.flush()

    reports = []
    for source in sources:
        report = index_source(
            store, source, config, full=args.full, progress=progress if show_progress else None
        )
        if show_progress:
            sys.stderr.write("\r\033[K")
        reports.append(report.to_dict())
        if not args.json:
            print(
                f"{report.source}: +{report.added} added, ~{report.updated} updated, "
                f"-{report.removed} removed, {report.unchanged} unchanged, "
                f"{report.failed} failed, {report.empty} empty, "
                f"{report.too_large} too large; {report.names} names ({report.elapsed_ms} ms)"
            )
    embedding = None
    if not args.no_embed and config.embedding_provider != "none":
        embedding = _embed(store, config, show_progress, quiet=args.json)
    if args.json:
        _print_json({"reports": reports, "embedding": embedding})
    return 0


def _embed(store: Store, config, show_progress: bool, quiet: bool) -> dict | None:
    from .index import embed_pending
    from .providers.embedding import EmbeddingUnavailable, get_embedder

    stored = store.vector_model()
    pending = store.vector_counts()[1]
    if pending == 0 and stored is not None and stored[0] == config.embedding_model:
        return None
    try:
        embedder = get_embedder(config)
    except EmbeddingUnavailable as e:
        if not quiet:
            print(f"embedding skipped: {e}", file=sys.stderr)
        return {"skipped": str(e)}

    def progress(done: int, total: int) -> None:
        sys.stderr.write(f"\r\033[K  embedding {done}/{total} chunks")
        sys.stderr.flush()

    report = embed_pending(store, embedder, progress=progress if show_progress else None)
    if show_progress:
        sys.stderr.write("\r\033[K")
    if not quiet:
        note = " (model changed: all vectors rebuilt)" if report.reset else ""
        print(f"embedded {report.embedded} chunks with {report.model} ({report.elapsed_ms} ms){note}")
    return report.to_dict()


def cmd_search(args, store: Store, config) -> int:
    exts = [e for e in (args.ext or "").split(",") if e] or None
    query = " ".join(args.query)
    if args.deep and args.kind not in (None, "hybrid"):
        return _fail("--deep reranks hybrid results; use it with --kind hybrid")
    args.kind = args.kind or ("hybrid" if args.deep else "text")
    if args.kind == "name":
        from .names import search_names

        only_in = str(Path(args.only_in).expanduser().resolve()) if args.only_in else None
        data = search_names(
            store, query, limit=args.limit, source=args.source, exts=exts, only_in=only_in
        )
    elif args.kind == "text":
        from .search import search_text

        data = search_text(store, query, limit=args.limit, source=args.source, exts=exts)
    else:
        from .providers.embedding import ProviderUnavailable, get_embedder
        from .search import NoVectors, search_hybrid, search_semantic

        options = {"limit": args.limit, "source": args.source, "exts": exts}
        reply = None
        if not args.no_daemon:
            from . import client

            # A running daemon already has the models in memory; loading them here takes seconds.
            reply = client.search(
                config,
                {
                    "q": query,
                    "kind": args.kind,
                    "n": args.limit,
                    "source": args.source,
                    "ext": args.ext,
                    "deep": "1" if args.deep else None,
                },
            )
        try:
            if reply is not None:
                if reply.get("data") is None:
                    return _fail(reply.get("error") or "the daemon could not answer")
                data = reply["data"]
            elif args.kind == "semantic":
                data = search_semantic(store, get_embedder(config), query, **options)
            else:
                reranker = None
                if args.deep:
                    from .providers.rerank import get_reranker

                    reranker = get_reranker(config)
                data = search_hybrid(
                    store,
                    get_embedder(config),
                    query,
                    reranker=reranker,
                    rerank_depth=config.rerank_depth,
                    **options,
                )
        except (ProviderUnavailable, NoVectors) as e:
            return _fail(str(e))
    if args.json:
        _print_json(data)
        return 0
    if not data["results"]:
        print(f"no results ({data['elapsed_ms']} ms)")
        return 0
    for rank, r in enumerate(data["results"], start=1):
        match = r["match"]
        if data["kind"] == "name":
            kind = "folder" if r["is_dir"] else _human_size(r["size"])
            print(f"{rank:2}. {_highlight(match['snippet'])}  {kind}  {r['modified'][:10]}")
            print(f"    {_short_path(r['path'])}")
            continue
        where = f"p.{match['page']}" if match["page"] is not None else f"L{match['line']}"
        print(f"{rank:2}. {r['name']}  [{where}]  score {r['score']:.2f}  {_human_size(r['size'])}")
        print(f"    {_short_path(r['path'])}")
        print(f"    {_highlight(match['snippet'])}")
    print(f"\n{len(data['results'])} results ({data['elapsed_ms']} ms)")
    return 0


def _parse_lines(value: str) -> tuple[int, int]:
    start, _, end = value.partition("-")
    try:
        return int(start), int(end or start)
    except ValueError:
        raise argparse.ArgumentTypeError("expected A-B, e.g. 10-40") from None


def cmd_get(args, store: Store, config) -> int:
    from .search import get_text

    path = str(Path(args.path).expanduser().resolve())
    data = get_text(store, path, page=args.page, lines=args.lines)
    if data is None:
        data = get_text(store, str(Path(args.path).expanduser().absolute()), page=args.page, lines=args.lines)
    if data is None:
        return _fail(f"not indexed: {path}")
    if args.json:
        _print_json(data)
    elif data["status"] == "failed":
        return _fail(f"extraction failed for {path}: {data['error']}")
    else:
        print(data["text"])
    return 0


def cmd_status(args, store: Store, config) -> int:
    from .index import describe_index

    data = describe_index(store, config)
    if args.json:
        _print_json(data)
        return 0
    print(f"index: {_short_path(data['db_path'])} ({_human_size(data['db_bytes'])})")
    print(f"sources: {len(data['sources'])}")
    for s in data["sources"]:
        print(f"  {s['name']}\t{_source_summary(s)}\t{_short_path(s['path'])}")
    statuses = ", ".join(f"{n} {status}" for status, n in data["files_by_status"].items()) or "0"
    print(f"files: {statuses}")
    print(f"chunks: {data['chunks']}")
    print(f"names: {data['names']}")
    embedding = data["embedding"]
    if embedding["model"]:
        print(f"embeddings: {embedding['embedded']} chunks, {embedding['pending']} pending ({embedding['model']})")
    else:
        print("embeddings: none (run `qany index`)")
    if data["files_by_ext"]:
        print("by extension: " + ", ".join(f"{e} {n}" for e, n in data["files_by_ext"].items()))
    for f in data["failed"]:
        print(f"  failed: {_short_path(f['path'])}: {f['error']}")
    return 0


def cmd_mcp(args, store: Store, config) -> int:
    from .mcp_server import serve

    store.close()
    serve(config)
    return 0


def cmd_gui(args, store: Store, config) -> int:
    from .gui.server import serve

    store.close()
    return serve(port=args.port, open_browser=not args.no_open, watch=not args.no_watch)


def cmd_serve(args, store: Store, config) -> int:
    from .gui.server import serve

    store.close()
    return serve(port=args.port, open_browser=False, watch=not args.no_watch)


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", help="output JSON")

    parser = argparse.ArgumentParser(prog="qany", description="Search local files of any format.")
    parser.add_argument("--version", action="version", version=f"qany {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    source = sub.add_parser("source", help="manage indexed directories")
    source_sub = source.add_subparsers(dest="source_command", required=True)
    p = source_sub.add_parser("add", parents=[common], help="register a directory")
    p.add_argument("dir")
    p.add_argument("--name", help="source name (default: directory name)")
    p.add_argument(
        "--names-only",
        action="store_true",
        help="index file and folder names only, not contents (for wide areas such as the home directory)",
    )
    p.set_defaults(func=cmd_source_add)
    p = source_sub.add_parser("list", parents=[common], help="list registered directories")
    p.set_defaults(func=cmd_source_list)
    p = source_sub.add_parser("remove", parents=[common], help="unregister a directory")
    p.add_argument("name", help="source name or path")
    p.set_defaults(func=cmd_source_remove)

    p = sub.add_parser("index", parents=[common], help="update the index")
    p.add_argument("--full", action="store_true", help="re-extract every file")
    p.add_argument("--source", help="only this source")
    p.add_argument("--no-embed", action="store_true", help="skip computing embeddings for semantic search")
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("search", parents=[common], help="search file contents or file names")
    p.add_argument("query", nargs="+")
    p.add_argument(
        "--kind",
        choices=["text", "semantic", "hybrid", "name"],
        help="text: exact words in indexed sources (default); semantic: by meaning; "
        "hybrid: text and semantic fused; name: file and folder names in indexed sources",
    )
    p.add_argument(
        "--deep",
        action="store_true",
        help="hybrid search, then a reranking model reorders the top results (slower, more accurate)",
    )
    p.add_argument(
        "--no-daemon",
        action="store_true",
        help="load the models in this process even when `qany serve` is running",
    )
    p.add_argument("-n", "--limit", type=int, default=10, help="max results (default 10)")
    p.add_argument("--source", help="only this source")
    p.add_argument("--ext", help="comma-separated extensions, e.g. pdf,md")
    p.add_argument("--only-in", metavar="DIR", help="only under this directory (name search)")
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("get", parents=[common], help="print the extracted text of a file")
    p.add_argument("path")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--page", type=int)
    group.add_argument("--lines", type=_parse_lines, metavar="A-B")
    p.set_defaults(func=cmd_get)

    p = sub.add_parser("status", parents=[common], help="show index status")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("mcp", help="run as an MCP server over stdio, for AI agents")
    p.set_defaults(func=cmd_mcp)

    p = sub.add_parser(
        "serve",
        help="run in the background of your work: keeps the models loaded for fast searches "
        "and re-indexes folders when files change",
    )
    p.add_argument("--port", type=int, default=8765, help="port to listen on (default 8765; 0 picks a free one)")
    p.add_argument("--no-watch", action="store_true", help="do not re-index when files change")
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("gui", help="like serve, and open the search page in the browser")
    p.add_argument("--port", type=int, default=8765, help="port to listen on (default 8765; 0 picks a free one)")
    p.add_argument("--no-open", action="store_true", help="do not open the browser")
    p.add_argument("--no-watch", action="store_true", help="do not re-index when files change")
    p.set_defaults(func=cmd_gui)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config()
    store = Store(config.db_path)
    try:
        return args.func(args, store, config)
    finally:
        store.close()


if __name__ == "__main__":
    sys.exit(main())
