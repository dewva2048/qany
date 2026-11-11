from __future__ import annotations

from pathlib import Path

from . import Extraction, ExtractionError, Segment, register

MARKDOWN_EXTENSIONS = ["md", "markdown", "mdx"]

TEXT_EXTENSIONS = [
    "txt", "text", "log", "rst", "org", "adoc", "tex",
    "csv", "tsv", "json", "jsonl", "yaml", "yml", "toml", "ini", "cfg", "conf", "xml",
    "py", "js", "jsx", "ts", "tsx", "mjs", "cjs", "rb", "go", "rs", "java", "kt", "swift",
    "c", "h", "cc", "cpp", "hpp", "cs", "php", "lua", "r", "scala", "dart", "sql",
    "sh", "bash", "zsh", "fish", "ps1", "bat",
    "css", "scss", "vue", "svelte",
]  # fmt: skip

# cp932 is tried after UTF-8 because legacy Japanese text files are commonly Shift_JIS.
_ENCODINGS = ["utf-8-sig", "cp932"]


def decode(data: bytes) -> str:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    if b"\x00" in data[:8192]:
        raise ExtractionError("binary content")
    for encoding in _ENCODINGS:
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ExtractionError("unknown text encoding")


def _extract_text(path: Path) -> Extraction:
    return Extraction([Segment(decode(path.read_bytes()))])


def _extract_markdown(path: Path) -> Extraction:
    return Extraction([Segment(decode(path.read_bytes()))], markdown=True)


register("text", 1, TEXT_EXTENSIONS, _extract_text)
register("markdown", 1, MARKDOWN_EXTENSIONS, _extract_markdown)
