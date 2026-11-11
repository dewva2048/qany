from __future__ import annotations

import re
from pathlib import Path

from . import Extraction, ExtractionError, Segment, register
from .plaintext import decode

DOCUMENT_EXTENSIONS = [
    "pdf",
    "docx", "doc", "odt", "rtf",
    "pptx", "ppt", "odp",
    "xlsx", "xls", "ods",
    "html", "htm",
    "epub", "eml", "msg",
]  # fmt: skip

_PAGINATED = {"pdf", "pptx", "ppt", "odp"}
_HTML = {"html", "htm"}
_CHARSET = re.compile(rb"charset\s*=\s*[\"']?\s*([\w.:-]+)", re.IGNORECASE)
# Pages labeled Shift_JIS routinely contain Windows-only characters that only cp932 decodes.
_CODEC_ALIASES = {"shift_jis": "cp932", "shift-jis": "cp932", "sjis": "cp932", "x-sjis": "cp932"}


def _decode_html(data: bytes) -> str:
    match = _CHARSET.search(data[:4096])
    if match:
        declared = match.group(1).decode("ascii", "replace").lower()
        try:
            return data.decode(_CODEC_ALIASES.get(declared, declared))
        except (LookupError, UnicodeDecodeError):
            pass
    return decode(data)


def _extract_document(path: Path) -> Extraction:
    # Imported lazily: kreuzberg is slow to import and search commands never need it.
    import kreuzberg
    from kreuzberg import ExtractionConfig, PageConfig

    ext = path.suffix.lstrip(".").lower()
    paginated = ext in _PAGINATED
    config = ExtractionConfig(
        output_format="markdown",
        pages=PageConfig(extract_pages=True) if paginated else None,
    )
    try:
        if ext in _HTML:
            # kreuzberg reads HTML as UTF-8 regardless of its declared charset.
            html = _decode_html(path.read_bytes())
            result = kreuzberg.extract_bytes_sync(html.encode("utf-8"), "text/html", config=config)
        else:
            result = kreuzberg.extract_file_sync(path, config=config)
    except ExtractionError:
        raise
    except Exception as e:
        raise ExtractionError(f"{type(e).__name__}: {e}") from e

    if paginated and result.pages:
        segments = [
            Segment(page["content"], page["page_number"])
            for page in result.pages
            if page["content"].strip()
        ]
        return Extraction(segments, markdown=False)
    return Extraction([Segment(result.content)], markdown=True)


# Version 2: HTML is decoded with its declared charset.
register("kreuzberg", 2, DOCUMENT_EXTENSIONS, _extract_document)
