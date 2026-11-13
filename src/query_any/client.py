"""Talks to a running daemon, so the CLI can use the models it keeps loaded."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from .config import Config

TOKEN_HEADER = "X-Qany-Token"


def state_path(config: Config) -> Path:
    """Where a daemon serving this index records how to reach it."""
    return config.db_path.with_suffix(".daemon.json")


def write_state(config: Config, port: int, token: str) -> None:
    path = state_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as f:
        json.dump({"port": port, "token": token, "pid": os.getpid()}, f)


def clear_state(config: Config) -> None:
    path = state_path(config)
    try:
        if json.loads(path.read_text(encoding="utf-8")).get("pid") == os.getpid():
            path.unlink()
    except (OSError, ValueError):
        pass


def search(config: Config, params: dict, timeout: float = 120) -> dict | None:
    """Run a search on the daemon. Returns its reply ({"data": ..., "error": ...}), or None
    when no daemon is reachable."""
    try:
        state = json.loads(state_path(config).read_text(encoding="utf-8"))
        url = f"http://127.0.0.1:{int(state['port'])}/api/search?" + urllib.parse.urlencode(
            {k: v for k, v in params.items() if v not in (None, "", False)}
        )
        request = urllib.request.Request(url, headers={TOKEN_HEADER: str(state["token"])})
    except (OSError, ValueError, KeyError):
        return None
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError):
        # Not running any more (a stale state file), or not answering.
        return None
