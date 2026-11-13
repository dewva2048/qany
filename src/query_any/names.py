"""File-name search over the whole machine, backed by Spotlight (mdfind)."""

from __future__ import annotations

import os
import re
import subprocess
import time
import unicodedata
from datetime import datetime
from pathlib import Path

from .search import _MARK_CLOSE, _MARK_OPEN, parse_terms

# mdfind has no result limit, so reading stops after this many paths.
_MAX_CANDIDATES = 2000
_TIMEOUT_SECONDS = 10
# Path components that are almost never what a person is looking for.
_NOISE = re.compile(r"/(Library|node_modules|\.[^/]+|__pycache__)(/|$)")


class NameSearchError(Exception):
    pass


def build_query(terms: list[str]) -> str:
    def clause(term: str) -> str:
        escaped = re.sub(r'(["\\*])', r"\\\1", term)
        return f'kMDItemFSName == "*{escaped}*"cd'

    return " && ".join(clause(t) for t in terms)


def _run_mdfind(query: str, only_in: str | None) -> list[str]:
    command = ["mdfind"]
    if only_in:
        command += ["-onlyin", only_in]
    command.append(query)
    try:
        process = subprocess.Popen(
            command,
            # The MCP server speaks its protocol over stdin, which a child must not share.
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except FileNotFoundError:
        raise NameSearchError("mdfind not found; file-name search needs macOS Spotlight") from None
    paths: list[str] = []
    deadline = time.monotonic() + _TIMEOUT_SECONDS
    assert process.stdout is not None
    for line in process.stdout:
        paths.append(line.rstrip("\n"))
        if len(paths) >= _MAX_CANDIDATES or time.monotonic() > deadline:
            process.kill()
            break
    process.wait()
    return paths


def rank(paths: list[str], terms: list[str], include_noise: bool = False) -> list[tuple[float, str]]:
    """Score paths by how well the file name matches; higher is better."""
    lowered_terms = [t.lower() for t in terms]
    home = str(Path.home())
    scored = []
    for path in paths:
        if not include_noise and _NOISE.search(path):
            continue
        name = unicodedata.normalize("NFC", os.path.basename(path)).lower()
        stem = name.rsplit(".", 1)[0]
        score = 0.0
        for term in lowered_terms:
            if stem == term or name == term:
                score += 3
            elif name.startswith(term):
                score += 2
            elif term in name:
                score += 1
        # Among equal matches prefer short names and files under the home directory.
        score += 1 / (1 + len(name)) + (0.5 if path.startswith(home + "/") else 0)
        scored.append((score, path))
    scored.sort(key=lambda pair: (-pair[0], pair[1]))
    return scored


def _mark(name: str, terms: list[str]) -> str:
    pattern = "|".join(re.escape(t) for t in sorted(terms, key=len, reverse=True))
    return re.sub(pattern, lambda m: f"{_MARK_OPEN}{m.group(0)}{_MARK_CLOSE}", name, flags=re.IGNORECASE)


def search_names(
    query: str,
    *,
    limit: int = 10,
    exts: list[str] | None = None,
    only_in: str | None = None,
    include_noise: bool = False,
) -> dict:
    started = time.perf_counter()
    terms = parse_terms(query)
    results = []
    if terms:
        wanted = {e.lower().lstrip(".") for e in exts} if exts else None
        for score, path in rank(_run_mdfind(build_query(terms), only_in), terms, include_noise):
            ext = os.path.splitext(path)[1].lstrip(".").lower()
            if wanted is not None and ext not in wanted:
                continue
            try:
                stat = os.stat(path)
            except OSError:
                continue
            name = unicodedata.normalize("NFC", os.path.basename(path))
            is_dir = os.path.isdir(path)
            results.append(
                {
                    "path": path,
                    "name": name,
                    "ext": "" if is_dir else ext,
                    "source": None,
                    "is_dir": is_dir,
                    "size": stat.st_size,
                    "modified": datetime.fromtimestamp(stat.st_mtime).astimezone().isoformat(timespec="seconds"),
                    "score": round(score, 4),
                    "match": {"page": None, "line": None, "heading": None, "snippet": _mark(name, terms)},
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
