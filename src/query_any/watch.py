"""Keeps the index current: re-indexes a source shortly after files in it change."""

from __future__ import annotations

import sys
import threading
from pathlib import Path

from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

from .service import Service
from .store import Store

# Reading a file is not a change.
_IGNORED_EVENTS = {"opened", "closed_no_write"}


class _Handler(FileSystemEventHandler):
    def __init__(self, watcher: "Watcher", source: str):
        self._watcher = watcher
        self._source = source

    def on_any_event(self, event) -> None:
        if event.event_type in _IGNORED_EVENTS:
            return
        paths = [event.src_path, getattr(event, "dest_path", "")]
        if all(not p or self._watcher.is_own_file(str(p)) for p in paths):
            return
        self._watcher.mark(self._source)


class Watcher:
    def __init__(self, service: Service, delay: float = 2.0, on_indexed=None):
        self._service = service
        # Saving a file produces a burst of events; wait until they stop.
        self._delay = delay
        self._on_indexed = on_indexed
        self._observer = Observer()
        self._watched: dict[str, object] = {}
        self._dirty: set[str] = set()
        self._timer: threading.Timer | None = None
        self._lock = threading.Lock()
        db = str(service.config.db_path)
        # The index itself may sit inside a watched folder; its own writes are not changes.
        self._own_prefixes = (db, str(Path(db).with_suffix(".daemon.json")))

    def is_own_file(self, path: str) -> bool:
        return path.startswith(self._own_prefixes)

    def start(self) -> None:
        self.sync()
        self._observer.start()

    def stop(self) -> None:
        with self._lock:
            if self._timer:
                self._timer.cancel()
        self._observer.stop()
        self._observer.join(timeout=5)

    def sync(self) -> None:
        """Watch exactly the sources registered now."""
        store = Store(self._service.config.db_path)
        try:
            sources = {s["name"]: s["path"] for s in store.list_sources()}
        finally:
            store.close()
        with self._lock:
            for name in set(self._watched) - set(sources):
                self._observer.unschedule(self._watched.pop(name))
            for name, path in sources.items():
                if name not in self._watched and Path(path).is_dir():
                    self._watched[name] = self._observer.schedule(
                        _Handler(self, name), path, recursive=True
                    )

    def mark(self, source: str) -> None:
        with self._lock:
            self._dirty.add(source)
            if self._timer:
                self._timer.cancel()
            self._timer = threading.Timer(self._delay, self._run)
            self._timer.daemon = True
            self._timer.start()

    def _run(self) -> None:
        with self._lock:
            dirty, self._dirty = self._dirty, set()
        for source in sorted(dirty):
            try:
                result = self._service.index(source=source)
            except Exception as e:  # keep watching whatever one run does
                print(f"qany: indexing {source} failed: {e}", file=sys.stderr, flush=True)
                continue
            if self._on_indexed:
                self._on_indexed(source, result)
