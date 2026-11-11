"""Split extracted text into chunks.

Chunks are contiguous, non-overlapping line ranges, so joining a file's chunks
with newlines reproduces the extracted text.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from .extract import Extraction

_HEADING = re.compile(r"^#{1,6}\s+(.*\S)")
_SENTENCE_END = re.compile(r"[。．.!?！？]")
# A cut point must leave at least this share of the size limit in the chunk.
_MIN_FILL = 0.4


@dataclass
class Chunk:
    text: str
    page: int | None
    line_start: int
    line_end: int
    heading: str | None


def normalize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return unicodedata.normalize("NFC", text)


def _split_long_line(line: str, max_chars: int) -> list[str]:
    pieces = []
    while len(line) > max_chars:
        cut = max_chars
        ends = [m.end() for m in _SENTENCE_END.finditer(line, int(max_chars * _MIN_FILL), max_chars)]
        if ends:
            cut = ends[-1]
        pieces.append(line[:cut])
        line = line[cut:]
    pieces.append(line)
    return pieces


def _chunk_segment(
    text: str, page: int | None, markdown: bool, max_chars: int, heading: str | None
) -> tuple[list[Chunk], str | None]:
    chunks: list[Chunk] = []
    # Buffered lines as (line_number, text); a long line yields several entries.
    buf: list[tuple[int, str]] = []
    buf_len = 0
    buf_heading = heading
    last_blank = -1  # index in buf of the most recent blank line

    def flush(upto: int | None = None) -> None:
        nonlocal buf, buf_len, buf_heading, last_blank
        taken = buf if upto is None else buf[:upto]
        rest = [] if upto is None else buf[upto:]
        body = join_pieces(taken)
        if body.strip():
            chunks.append(Chunk(body, page, taken[0][0], taken[-1][0], buf_heading))
        buf = rest
        buf_len = sum(len(t) + 1 for _, t in buf)
        buf_heading = heading
        last_blank = -1

    for number, raw in enumerate(text.split("\n"), start=1):
        match = _HEADING.match(raw) if markdown else None
        if match:
            if buf_len >= max_chars * _MIN_FILL:
                flush()
            heading = match.group(1)
            if not buf:
                buf_heading = heading

        for piece in _split_long_line(raw, max_chars):
            if buf and buf_len + len(piece) > max_chars:
                if last_blank >= 0 and buf_len_until(buf, last_blank) >= max_chars * _MIN_FILL:
                    flush(last_blank + 1)
                else:
                    flush()
            if not buf:
                buf_heading = heading
            buf.append((number, piece))
            buf_len += len(piece) + 1
            if not piece.strip():
                last_blank = len(buf) - 1

    flush()
    return chunks, heading


def join_pieces(pieces: list[tuple[int, str]]) -> str:
    """Join (line_number, text) pieces; pieces of one split line are rejoined as-is."""
    out: list[str] = []
    previous = None
    for number, text in pieces:
        if previous is not None and number != previous:
            out.append("\n")
        out.append(text)
        previous = number
    return "".join(out)


def buf_len_until(buf: list[tuple[int, str]], index: int) -> int:
    return sum(len(t) + 1 for _, t in buf[: index + 1])


def chunk_extraction(extraction: Extraction, max_chars: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    heading: str | None = None
    for segment in extraction.segments:
        produced, heading = _chunk_segment(
            normalize(segment.text), segment.page, extraction.markdown, max_chars, heading
        )
        chunks.extend(produced)
    return chunks
