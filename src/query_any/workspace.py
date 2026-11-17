"""Workspaces: separate indexes, each with its own registered folders and settings.

A workspace is a directory holding an index (and optionally a config.toml). Which one a
command uses is decided here, from the most specific wish to the least.
"""

from __future__ import annotations

import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from . import system

DEFAULT = "default"
ENV = "QANY_WORKSPACE"
# A file naming the workspace to use in the folder it sits in, and below.
LINK_FILE = ".qany"
_NAME = re.compile(r"[a-z0-9][a-z0-9_-]*")


class WorkspaceError(Exception):
    pass


@dataclass(frozen=True)
class Workspace:
    name: str
    # Why this workspace was chosen, for showing to the user.
    reason: str = ""

    @property
    def directory(self) -> Path:
        # The index that existed before workspaces is the default one and stays where it was.
        if self.name == DEFAULT:
            return system.data_dir()
        return system.data_dir() / "workspaces" / self.name

    @property
    def db_path(self) -> Path:
        return self.directory / "index.sqlite"

    @property
    def config_path(self) -> Path:
        return self.directory / "config.toml"

    def exists(self) -> bool:
        return self.name == DEFAULT or self.directory.is_dir()


def _check_name(name: str) -> str:
    if not _NAME.fullmatch(name):
        raise WorkspaceError(
            f"invalid workspace name: {name!r} (use lowercase letters, digits, '-' and '_')"
        )
    return name


def _current_file() -> Path:
    return system.data_dir() / "current"


def names() -> list[str]:
    root = system.data_dir() / "workspaces"
    found = sorted(p.name for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
    return [DEFAULT] + [n for n in found if n != DEFAULT]


def _existing(name: str, reason: str) -> Workspace:
    workspace = Workspace(_check_name(name), reason)
    if not workspace.exists():
        raise WorkspaceError(
            f"no such workspace: {name} ({reason}); create it with `qany workspace create {name}`"
        )
    return workspace


def find_link(start: Path) -> Path | None:
    """The nearest `.qany` file in `start` or a folder above it."""
    for directory in [start, *start.parents]:
        candidate = directory / LINK_FILE
        if candidate.is_file():
            return candidate
    return None


def global_default() -> Workspace:
    """The workspace chosen with `qany workspace use`, for callers without a folder or a
    terminal of their own (the daemon, Raycast)."""
    try:
        name = _current_file().read_text(encoding="utf-8").strip()
    except OSError:
        name = ""
    if name and _NAME.fullmatch(name) and Workspace(name).exists():
        return Workspace(name, "chosen with `qany workspace use`")
    return Workspace(DEFAULT, "no workspace chosen")


def resolve(explicit: str | None = None, cwd: Path | None = None) -> Workspace:
    """Pick the workspace for a command: the -w flag, then QANY_WORKSPACE, then a `.qany`
    file in or above the current folder, then the global default."""
    if explicit:
        return _existing(explicit, "given with -w")
    if name := os.environ.get(ENV, "").strip():
        return _existing(name, f"set by {ENV}")
    link = find_link((cwd or Path.cwd()).resolve())
    if link is not None:
        name = link.read_text(encoding="utf-8").strip()
        if name:
            return _existing(name, f"named in {link}")
    return global_default()


def create(name: str) -> Workspace:
    workspace = Workspace(_check_name(name))
    if workspace.exists():
        raise WorkspaceError(f"workspace already exists: {name}")
    workspace.directory.mkdir(parents=True)
    return workspace


def use(name: str) -> Workspace:
    workspace = _existing(name, "asked for")
    path = _current_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(workspace.name + "\n", encoding="utf-8")
    return workspace


def link(name: str, directory: Path) -> Path:
    workspace = _existing(name, "asked for")
    path = directory / LINK_FILE
    path.write_text(workspace.name + "\n", encoding="utf-8")
    return path


def rename(old: str, new: str) -> Workspace:
    source = _existing(old, "asked for")
    if source.name == DEFAULT:
        raise WorkspaceError("the default workspace cannot be renamed")
    target = Workspace(_check_name(new))
    if target.exists():
        raise WorkspaceError(f"workspace already exists: {new}")
    source.directory.rename(target.directory)
    if _read_current() == old:
        use(new)
    return target


def _read_current() -> str:
    try:
        return _current_file().read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def remove(name: str) -> None:
    """Delete a workspace's index and settings. The documents themselves are not touched."""
    workspace = _existing(name, "asked for")
    if workspace.name == DEFAULT:
        raise WorkspaceError("the default workspace cannot be removed")
    shutil.rmtree(workspace.directory)
    if _read_current() == name:
        _current_file().unlink(missing_ok=True)
