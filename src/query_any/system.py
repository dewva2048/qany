"""Everything that differs between operating systems: where files live and how to open them."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def data_dir() -> Path:
    """Where indexes and the daemon's state are kept."""
    if env := os.environ.get("QANY_DATA_DIR"):
        return Path(env).expanduser()
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "query_any"
    return Path.home() / ".local" / "share" / "query_any"


def config_dir() -> Path:
    if sys.platform == "win32":
        return Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming") / "query_any"
    return Path.home() / ".config" / "query_any"


def home_excludes(root: Path) -> list[str]:
    """Extra exclude patterns for a names-only scan of `root`: application data, an
    enormous number of files nobody looks for by name."""
    if root != Path.home():
        return []
    if sys.platform == "darwin":
        return ["/Library/"]
    if sys.platform == "win32":
        return ["/AppData/"]
    return []


def open_command(path: Path, reveal: bool = False) -> list[str]:
    """The command that opens `path` with its default application, or shows it in the
    file manager when `reveal` is set."""
    if sys.platform == "darwin":
        return ["open", "-R", str(path)] if reveal else ["open", str(path)]
    if sys.platform == "win32":
        return ["explorer", f"/select,{path}"] if reveal else ["cmd", "/c", "start", "", str(path)]
    # Linux desktops have no common way to select a file; show its folder instead.
    return ["xdg-open", str(path.parent if reveal else path)]


def open_path(path: Path, reveal: bool = False) -> tuple[list[str], int]:
    command = open_command(path, reveal)
    try:
        return command, subprocess.run(command, capture_output=True, text=True).returncode
    except OSError:
        return command, 127


def open_url(url: str) -> None:
    import webbrowser

    webbrowser.open(url)
