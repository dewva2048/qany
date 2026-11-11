from __future__ import annotations

from pathlib import Path

from . import Extraction, ExtractionError, Segment, register

DOCUMENT_EXTENSIONS = [
    "pdf",
    "docx", "doc", "odt", "rtf",
    "pptx", "ppt", "odp",
    "xlsx", "xls", "ods",
    "html", "htm",
    "epub", "eml", "msg",
]  # fmt: skip

_PAGINATED = {"pdf", "pptx", "ppt", "odp"}


def _extract_document(path: Path) -> Extraction:
    # Imported lazily: kreuzberg is slow to import and search commands never need it.
    import kreuzberg
    from kreuzberg import ExtractionConfig, PageConfig

    paginated = path.suffix.lstrip(".").lower() in _PAGINATED
    config = ExtractionConfig(
        output_format="markdown",
        pages=PageConfig(extract_pages=True) if paginated else None,
    )
    try:
        result = kreuzberg.extract_file_sync(path, config=config)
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


register("kreuzberg", DOCUMENT_EXTENSIONS, _extract_document)
