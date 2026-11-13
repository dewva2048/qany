from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

from pathspec import PathSpec

from .config import Config

_Specs = list[tuple[Path, PathSpec]]


def _ignored(path: Path, is_dir: bool, specs: _Specs) -> bool:
    for base, spec in specs:
        relative = path.relative_to(base).as_posix() + ("/" if is_dir else "")
        if spec.match_file(relative):
            return True
    return False


def iter_entries(root: Path, config: Config) -> Iterator[tuple[Path, os.DirEntry]]:
    """Yield the directories and regular files under `root`, honoring excludes and
    .gitignore files. A directory comes before its contents."""

    def visit(directory: Path, specs: _Specs) -> Iterator[tuple[Path, os.DirEntry]]:
        if config.respect_gitignore:
            gitignore = directory / ".gitignore"
            if gitignore.is_file():
                try:
                    lines = gitignore.read_text(encoding="utf-8", errors="replace").splitlines()
                    specs = specs + [(directory, PathSpec.from_lines("gitignore", lines))]
                except OSError:
                    pass
        try:
            entries = sorted(os.scandir(directory), key=lambda e: e.name)
        except OSError:
            return
        for entry in entries:
            if entry.is_symlink():
                continue
            if not config.include_hidden and entry.name.startswith("."):
                continue
            is_dir = entry.is_dir(follow_symlinks=False)
            path = Path(entry.path)
            if _ignored(path, is_dir, specs):
                continue
            if is_dir:
                yield path, entry
                yield from visit(path, specs)
            elif entry.is_file(follow_symlinks=False):
                yield path, entry

    yield from visit(root, [(root, PathSpec.from_lines("gitignore", config.excludes))])


def iter_files(root: Path, config: Config) -> Iterator[Path]:
    """Yield regular files under `root`, honoring excludes and .gitignore files."""
    for path, entry in iter_entries(root, config):
        if not entry.is_dir(follow_symlinks=False):
            yield path
