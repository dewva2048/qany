from query_any.chunk import chunk_extraction
from query_any.extract import Extraction, Segment


def chunks_of(text, max_chars=80, markdown=True):
    return chunk_extraction(Extraction([Segment(text)], markdown=markdown), max_chars)


def test_chunks_reassemble_to_original_text():
    text = "\n".join(f"line {i} " + "x" * (i % 7) for i in range(1, 60))
    chunks = chunks_of(text, markdown=False)
    assert len(chunks) > 1
    assert all(len(c.text) <= 80 for c in chunks)
    assert "\n".join(c.text for c in chunks) == text
    assert chunks[0].line_start == 1
    assert chunks[-1].line_end == 59
    for previous, following in zip(chunks, chunks[1:]):
        assert following.line_start == previous.line_end + 1


def test_cuts_before_heading_and_tracks_it():
    text = "# 概要\n\n" + "あ" * 40 + "\n\n## 詳細\n\n" + "い" * 40
    chunks = chunks_of(text)
    assert [c.heading for c in chunks] == ["概要", "詳細"]
    assert chunks[1].text.startswith("## 詳細")


def test_long_line_is_split_at_sentence_end():
    line = "これは長い文です。" * 30
    chunks = chunks_of(line, markdown=False)
    assert len(chunks) > 1
    assert all(len(c.text) <= 80 for c in chunks)
    assert all(c.text.endswith("。") for c in chunks)
    assert "".join(c.text for c in chunks) == line
    assert {(c.line_start, c.line_end) for c in chunks} == {(1, 1)}


def test_hash_is_not_a_heading_outside_markdown():
    chunks = chunks_of("# comment\nx = 1\n", markdown=False)
    assert chunks[0].heading is None


def test_pages_are_kept_separate():
    extraction = Extraction([Segment("一ページ目", 1), Segment("二ページ目", 2)])
    chunks = chunk_extraction(extraction, 80)
    assert [(c.page, c.text) for c in chunks] == [(1, "一ページ目"), (2, "二ページ目")]
