"""Text extractors, selected by file extension."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable


@dataclass
class Segment:
    """A run of extracted text. `page` is set for paginated formats."""

    text: str
    page: int | None = None


@dataclass
class Extraction:
    segments: list[Segment]
    markdown: bool = False


class ExtractionError(Exception):
    pass


Extractor = Callable[[Path], Extraction]

_REGISTRY: dict[str, tuple[str, Extractor]] = {}


def register(name: str, extensions: list[str], func: Extractor) -> None:
    for ext in extensions:
        _REGISTRY[ext.lower()] = (name, func)


def extractor_for(ext: str) -> tuple[str, Extractor] | None:
    return _REGISTRY.get(ext.lower())


def supported_extensions() -> list[str]:
    return sorted(_REGISTRY)


from . import documents, plaintext  # noqa: E402,F401  (registers the built-in extractors)
