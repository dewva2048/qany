from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import __version__, workspace
from .config import load_config
from .service import Service, ServiceError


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


def cmd_source_add(args, service: Service) -> int:
    source = service.add_source(args.dir, name=args.name, names_only=args.names_only)
    if args.json:
        _print_json(source)
    else:
        print(f"added source '{source['name']}': {source['path']}\nrun `qany index` to index it")
    return 0


def cmd_source_list(args, service: Service) -> int:
    sources = service.list_sources()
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


def cmd_source_remove(args, service: Service) -> int:
    service.remove_source(args.name)
    if args.json:
        _print_json({"removed": args.name})
    else:
        print(f"removed source '{args.name}' and its index entries")
    return 0


def cmd_index(args, service: Service) -> int:
    show_progress = not args.json and sys.stderr.isatty()

    def clear() -> None:
        if show_progress:
            sys.stderr.write("\r\033[K")
            sys.stderr.flush()

    def on_file(path: Path) -> None:
        sys.stderr.write(f"\r\033[K  {_short_path(str(path))[-100:]}")
        sys.stderr.flush()

    def on_report(report: dict) -> None:
        clear()
        if not args.json:
            print(
                f"{report['source']}: +{report['added']} added, ~{report['updated']} updated, "
                f"-{report['removed']} removed, {report['unchanged']} unchanged, "
                f"{report['failed']} failed, {report['empty']} empty, "
                f"{report['too_large']} too large; {report['names']} names ({report['elapsed_ms']} ms)"
            )

    def on_embed(done: int, total: int) -> None:
        sys.stderr.write(f"\r\033[K  embedding {done}/{total} chunks")
        sys.stderr.flush()

    result = service.index(
        source=args.source,
        full=args.full,
        embed=not args.no_embed,
        on_file=on_file if show_progress else None,
        on_report=on_report,
        on_embed=on_embed if show_progress else None,
    )
    clear()
    embedding = result["embedding"]
    if args.json:
        _print_json(result)
    elif embedding and "skipped" in embedding:
        print(f"embedding skipped: {embedding['skipped']}", file=sys.stderr)
    elif embedding:
        note = " (model changed: all vectors rebuilt)" if embedding["reset"] else ""
        print(
            f"embedded {embedding['embedded']} chunks with {embedding['model']} "
            f"({embedding['elapsed_ms']} ms){note}"
        )
    return 0


def cmd_search(args, service: Service) -> int:
    query = " ".join(args.query)
    if args.deep and args.kind not in (None, "hybrid"):
        return _fail("--deep reranks hybrid results; use it with --kind hybrid")
    kind = args.kind or ("hybrid" if args.deep else "text")
    data = None
    # An index named with QANY_DB is not one the daemon knows.
    if kind in ("semantic", "hybrid") and not args.no_daemon and service.config.workspace:
        from . import client

        # A running daemon already has the models in memory; loading them here takes seconds.
        reply = client.search(
            {
                "q": query,
                "workspace": service.config.workspace,
                "kind": kind,
                "n": args.limit,
                "source": args.source,
                "ext": args.ext,
                "deep": "1" if args.deep else None,
            },
        )
        if reply is not None:
            if reply.get("data") is None:
                return _fail(reply.get("error") or "the daemon could not answer")
            data = reply["data"]
    if data is None:
        data = service.search(
            query,
            kind=kind,
            limit=args.limit,
            source=args.source,
            exts=[e for e in (args.ext or "").split(",") if e] or None,
            only_in=args.only_in,
            deep=args.deep,
        )
    if args.json:
        _print_json(data)
        return 0
    if not data["results"]:
        print(f"no results ({data['elapsed_ms']} ms){_workspace_note(service)}")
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
    print(f"\n{len(data['results'])} results ({data['elapsed_ms']} ms){_workspace_note(service)}")
    return 0


def _workspace_note(service: Service) -> str:
    """Names the workspace once there is more than one to confuse."""
    name = service.config.workspace
    if name is None or len(workspace.names()) < 2:
        return ""
    return f"  [workspace: {name}]"


def _parse_lines(value: str) -> tuple[int, int]:
    start, _, end = value.partition("-")
    try:
        return int(start), int(end or start)
    except ValueError:
        raise argparse.ArgumentTypeError("expected A-B, e.g. 10-40") from None


def cmd_get(args, service: Service) -> int:
    data = service.get(args.path, page=args.page, lines=args.lines)
    if args.json:
        _print_json(data)
    elif data["status"] == "failed":
        return _fail(f"extraction failed for {data['path']}: {data['error']}")
    else:
        print(data["text"])
    return 0


def cmd_status(args, service: Service) -> int:
    data = service.status()
    if args.json:
        _print_json(data)
        return 0
    if data["workspace"] is not None:
        print(f"workspace: {data['workspace']} ({data['workspace_reason']})")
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
        onnx = ", ONNX" if embedding["onnx"] else ""
        print(
            f"embeddings: {embedding['embedded']} chunks, {embedding['pending']} pending "
            f"({embedding['model']}{onnx})"
        )
    else:
        print("embeddings: none (run `qany index`)")
    if data["files_by_ext"]:
        print("by extension: " + ", ".join(f"{e} {n}" for e, n in data["files_by_ext"].items()))
    for f in data["failed"]:
        print(f"  failed: {_short_path(f['path'])}: {f['error']}")
    return 0


def _describe(name: str) -> dict:
    """One row of `workspace list`. An index that was never written to is not opened,
    which would create it."""
    chosen = workspace.Workspace(name)
    row = {"name": name, "path": str(chosen.directory), "sources": 0, "files": 0, "db_bytes": 0}
    if chosen.db_path.exists():
        status = Service(load_config(chosen)).status()
        row["sources"] = len(status["sources"])
        row["files"] = sum(status["files_by_status"].values())
        row["db_bytes"] = status["db_bytes"]
    return row


def _in_effect() -> workspace.Workspace | None:
    try:
        return workspace.resolve()
    except workspace.WorkspaceError:
        return None


def cmd_workspace_list(args) -> int:
    current = _in_effect()
    rows = [_describe(name) for name in workspace.names()]
    for row in rows:
        row["current"] = current is not None and row["name"] == current.name
    if args.json:
        _print_json({"workspaces": rows})
        return 0
    for row in rows:
        mark = "*" if row["current"] else " "
        print(
            f"{mark} {row['name']}\t{row['sources']} sources\t{row['files']} files\t"
            f"{_human_size(row['db_bytes'])}"
        )
    if current is not None:
        print(f"\n* in effect here: {current.name} ({current.reason})")
    return 0


def cmd_workspace_create(args) -> int:
    created = workspace.create(args.name)
    if args.json:
        _print_json({"name": created.name, "path": str(created.directory)})
    else:
        print(
            f"created workspace '{created.name}'\n"
            f"use it with `qany -w {created.name} ...`, `qany workspace use {created.name}`, "
            f"or `qany workspace link {created.name}` in a project folder"
        )
    return 0


def cmd_workspace_use(args) -> int:
    chosen = workspace.use(args.name)
    if args.json:
        _print_json({"name": chosen.name})
        return 0
    print(f"default workspace is now '{chosen.name}'")
    in_effect = _in_effect()
    if in_effect is not None and in_effect.name != chosen.name:
        print(f"note: here '{in_effect.name}' still applies ({in_effect.reason})")
    return 0


def cmd_workspace_current(args) -> int:
    current = workspace.resolve()
    if args.json:
        _print_json({"name": current.name, "reason": current.reason, "path": str(current.directory)})
    else:
        print(f"{current.name} ({current.reason})")
    return 0


def cmd_workspace_link(args) -> int:
    name = args.name or workspace.resolve().name
    path = workspace.link(name, Path.cwd())
    if args.json:
        _print_json({"name": name, "file": str(path)})
    else:
        print(f"wrote {_short_path(str(path))}: commands run in this folder and below use '{name}'")
    return 0


def cmd_workspace_rename(args) -> int:
    renamed = workspace.rename(args.old, args.new)
    if args.json:
        _print_json({"name": renamed.name})
    else:
        print(f"renamed workspace '{args.old}' to '{renamed.name}'")
    return 0


def cmd_workspace_remove(args) -> int:
    row = _describe(args.name)
    if not args.yes:
        if not sys.stdin.isatty():
            return _fail("removing a workspace deletes its index; pass --yes to confirm")
        answer = input(
            f"delete workspace '{args.name}' and its index ({row['files']} files, "
            f"{_human_size(row['db_bytes'])})? the documents are not touched [y/N] "
        )
        if answer.strip().lower() not in ("y", "yes"):
            print("not removed")
            return 1
    workspace.remove(args.name)
    if args.json:
        _print_json({"removed": args.name})
    else:
        print(f"removed workspace '{args.name}' and its index")
    return 0


_SHELL_INIT = """\
# qany shell integration: `qany activate NAME` uses a workspace in this terminal only,
# `qany deactivate` goes back to the usual choice. Set up with:  eval "$(qany shell-init)"
qany() {
  case "$1" in
    activate)
      if [ -z "$2" ]; then echo "usage: qany activate NAME" >&2; return 2; fi
      command qany -w "$2" workspace check && export QANY_WORKSPACE="$2"
      ;;
    deactivate)
      unset QANY_WORKSPACE
      ;;
    *)
      command qany "$@"
      ;;
  esac
}
"""


def cmd_shell_init(args) -> int:
    sys.stdout.write(_SHELL_INIT)
    return 0


def cmd_workspace_check(args) -> int:
    """Succeeds if the workspace given with -w exists; used by the shell integration."""
    workspace.resolve(args.workspace)
    return 0


def cmd_model_convert(args, service: Service) -> int:
    both = not (args.embedding or args.rerank)
    if not args.json:
        print("converting to ONNX (needs PyTorch; takes a minute)...", file=sys.stderr)
    results = service.convert_models(embedding=both or args.embedding, rerank=both or args.rerank)
    if args.json:
        _print_json({"converted": results})
    else:
        for r in results:
            print(f"{r['model']} ({r['kind']}): {_human_size(r['bytes'])} in {_short_path(r['path'])} ({r['elapsed_ms'] / 1000:.0f} s)")
    return 0


def cmd_mcp(args, service: Service) -> int:
    from .mcp_server import serve

    serve(service)
    return 0


def cmd_gui(args, service: Service) -> int:
    from .daemon import serve

    return serve(service, port=args.port, open_browser=not args.no_open, watch=not args.no_watch)


def cmd_serve(args, service: Service) -> int:
    from .daemon import serve

    return serve(service, port=args.port, open_browser=False, watch=not args.no_watch)


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", help="output JSON")
    # Accepted before or after the subcommand; SUPPRESS keeps the latter from erasing the former.
    scoped = argparse.ArgumentParser(add_help=False)
    scoped.add_argument("-w", "--workspace", default=argparse.SUPPRESS, help=argparse.SUPPRESS)

    parser = argparse.ArgumentParser(prog="qany", description="Search local files of any format.")
    parser.add_argument("--version", action="version", version=f"qany {__version__}")
    parser.add_argument(
        "-w",
        "--workspace",
        metavar="NAME",
        help="use this workspace (default: QANY_WORKSPACE, a .qany file in this folder or "
        "above, or the one chosen with `qany workspace use`)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    source = sub.add_parser("source", help="manage indexed directories")
    source_sub = source.add_subparsers(dest="source_command", required=True)
    p = source_sub.add_parser("add", parents=[common, scoped], help="register a directory")
    p.add_argument("dir")
    p.add_argument("--name", help="source name (default: directory name)")
    p.add_argument(
        "--names-only",
        action="store_true",
        help="index file and folder names only, not contents (for wide areas such as the home directory)",
    )
    p.set_defaults(func=cmd_source_add)
    p = source_sub.add_parser("list", parents=[common, scoped], help="list registered directories")
    p.set_defaults(func=cmd_source_list)
    p = source_sub.add_parser("remove", parents=[common, scoped], help="unregister a directory")
    p.add_argument("name", help="source name or path")
    p.set_defaults(func=cmd_source_remove)

    p = sub.add_parser("index", parents=[common, scoped], help="update the index")
    p.add_argument("--full", action="store_true", help="re-extract every file")
    p.add_argument("--source", help="only this source")
    p.add_argument("--no-embed", action="store_true", help="skip computing embeddings for semantic search")
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("search", parents=[common, scoped], help="search file contents or file names")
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

    p = sub.add_parser("get", parents=[common, scoped], help="print the extracted text of a file")
    p.add_argument("path")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--page", type=int)
    group.add_argument("--lines", type=_parse_lines, metavar="A-B")
    p.set_defaults(func=cmd_get)

    p = sub.add_parser("status", parents=[common, scoped], help="show index status")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("mcp", parents=[scoped], help="run as an MCP server over stdio, for AI agents")
    p.set_defaults(func=cmd_mcp)

    p = sub.add_parser(
        "serve",
        parents=[scoped],
        help="run in the background of your work: keeps the models loaded for fast searches "
        "and re-indexes folders when files change",
    )
    p.add_argument("--port", type=int, default=8765, help="port to listen on (default 8765; 0 picks a free one)")
    p.add_argument("--no-watch", action="store_true", help="do not re-index when files change")
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("gui", parents=[scoped], help="like serve, and open the search page in the browser")
    p.add_argument("--port", type=int, default=8765, help="port to listen on (default 8765; 0 picks a free one)")
    p.add_argument("--no-open", action="store_true", help="do not open the browser")
    p.add_argument("--no-watch", action="store_true", help="do not re-index when files change")
    p.set_defaults(func=cmd_gui)

    model = sub.add_parser("model", help="manage the AI models")
    model_sub = model.add_subparsers(dest="model_command", required=True)
    p = model_sub.add_parser(
        "convert",
        parents=[common, scoped],
        help="convert the configured models to ONNX, which start and answer searches faster "
        "(needs PyTorch once; the converted models do not)",
    )
    p.add_argument("--embedding", action="store_true", help="only the embedding model")
    p.add_argument("--rerank", action="store_true", help="only the reranking model")
    p.set_defaults(func=cmd_model_convert)

    p = sub.add_parser(
        "shell-init",
        help='print shell functions for `qany activate NAME`; use as: eval "$(qany shell-init)" (zsh, bash)',
    )
    p.set_defaults(func=cmd_shell_init)

    for name in ("workspace", "ws"):
        group = sub.add_parser(
            name,
            help="manage workspaces: separate indexes with their own folders and settings"
            if name == "workspace"
            else argparse.SUPPRESS,
        )
        group_sub = group.add_subparsers(dest="workspace_command", required=True)
        p = group_sub.add_parser("list", parents=[common], help="list workspaces")
        p.set_defaults(func=cmd_workspace_list)
        p = group_sub.add_parser("create", parents=[common], help="create a workspace")
        p.add_argument("name")
        p.set_defaults(func=cmd_workspace_create)
        p = group_sub.add_parser("use", parents=[common], help="make a workspace the default everywhere")
        p.add_argument("name")
        p.set_defaults(func=cmd_workspace_use)
        p = group_sub.add_parser("current", parents=[common], help="show the workspace in effect and why")
        p.set_defaults(func=cmd_workspace_current)
        p = group_sub.add_parser(
            "link", parents=[common], help="use a workspace in this folder and below (writes a .qany file)"
        )
        p.add_argument("name", nargs="?", help="workspace name (default: the one in effect)")
        p.set_defaults(func=cmd_workspace_link)
        p = group_sub.add_parser("check", help=argparse.SUPPRESS)
        p.set_defaults(func=cmd_workspace_check)
        p = group_sub.add_parser("rename", parents=[common], help="rename a workspace")
        p.add_argument("old")
        p.add_argument("new")
        p.set_defaults(func=cmd_workspace_rename)
        p = group_sub.add_parser(
            "remove", parents=[common], help="delete a workspace's index (the documents are not touched)"
        )
        p.add_argument("name")
        p.add_argument("--yes", action="store_true", help="do not ask for confirmation")
        p.set_defaults(func=cmd_workspace_remove)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command in ("workspace", "ws", "shell-init"):
            return args.func(args)
        # An index named with QANY_DB stands outside the workspaces.
        chosen = None if os.environ.get("QANY_DB") else workspace.resolve(args.workspace)
        return args.func(args, Service(load_config(chosen)))
    except (ServiceError, workspace.WorkspaceError) as e:
        return _fail(str(e))


if __name__ == "__main__":
    sys.exit(main())
