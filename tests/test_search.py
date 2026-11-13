import pytest

from query_any.search import get_text, search_text


@pytest.fixture
def indexed(docs, store, reindex):
    (docs / "contract.md").write_text(
        "# 契約メモ\n\n本契約の更新は東京で行う。\n\n## 条件\n\n更新条件は年次で見直す。\n", encoding="utf-8"
    )
    (docs / "design.txt").write_text("検索エンジンの設計について。\nSearch Engine design.\n", encoding="utf-8")
    (docs / "long.md").write_text(
        "# 長い文書\n\n"
        + "\n\n".join(f"## 第{i}節\n\n" + f"第{i}節の本文。" * 20 for i in range(1, 8))
        + "\n\n## 最後\n\n富士山の標高は3776メートル。\n",
        encoding="utf-8",
    )
    reindex()
    return store


def names(data):
    return [r["name"] for r in data["results"]]


def test_finds_japanese_terms_of_three_or_more_characters(indexed):
    data = search_text(indexed, "検索エンジン")
    assert names(data) == ["design.txt"]
    match = data["results"][0]["match"]
    assert match["snippet"].startswith("<<検索エンジン>>の設計")
    assert match["line"] == 1


def test_finds_two_character_terms(indexed):
    assert names(search_text(indexed, "東京")) == ["contract.md"]
    assert names(search_text(indexed, "標高")) == ["long.md"]


def test_mixes_long_and_short_terms(indexed):
    data = search_text(indexed, "富士山 標高")
    assert names(data) == ["long.md"]
    match = data["results"][0]["match"]
    assert "<<富士山>>の<<標高>>" in match["snippet"]
    assert match["heading"] == "最後"


def test_ascii_search_ignores_case(indexed):
    assert names(search_text(indexed, "search engine")) == ["design.txt"]


def test_one_result_per_file(indexed):
    data = search_text(indexed, "節の本文")
    assert names(data) == ["long.md"]


def test_falls_back_to_any_term_when_no_chunk_has_all(indexed):
    assert set(names(search_text(indexed, "契約 設計"))) == {"contract.md", "design.txt"}
    assert set(names(search_text(indexed, "富士山 検索エンジン"))) == {"long.md", "design.txt"}


def test_filters_by_extension_and_source(indexed):
    assert names(search_text(indexed, "設計", exts=["md"])) == []
    assert names(search_text(indexed, "設計", exts=["txt"])) == ["design.txt"]
    assert names(search_text(indexed, "設計", source="other")) == []


def test_query_with_fts_syntax_characters_is_literal(indexed):
    for query in ['"', "AND OR NOT", "a* (b", "100%", "x_y", "-東京"]:
        search_text(indexed, query)
    assert names(search_text(indexed, "")) == []


def test_get_text_reproduces_file_and_slices_lines(indexed, docs):
    path = docs / "long.md"
    assert get_text(indexed, str(path))["text"] == path.read_text(encoding="utf-8")
    assert get_text(indexed, str(path), lines=(1, 3))["text"] == "# 長い文書\n\n## 第1節"
    assert get_text(indexed, str(docs / "missing.md")) is None


def test_results_report_how_strongly_they_match(indexed, docs, reindex):
    (docs / "phrase.txt").write_text("the quick brown fox jumps\n", encoding="utf-8")
    (docs / "scattered.txt").write_text("a brown dog, a quick cat, and a fox\n", encoding="utf-8")
    (docs / "partial.txt").write_text("only the fox appears here\n", encoding="utf-8")
    reindex()

    data = search_text(indexed, "quick brown fox")

    assert [(r["name"], r["level"]) for r in data["results"]] == [
        ("phrase.txt", "phrase"),
        ("scattered.txt", "all"),
        ("partial.txt", "any"),
    ]
    assert search_text(indexed, "東京")["results"][0]["level"] == "all"


def test_short_ascii_terms_match_whole_words_only(indexed, docs, reindex):
    (docs / "ai.txt").write_text("Rules for using AI in government.\n", encoding="utf-8")
    (docs / "said.txt").write_text("She said it again, plainly.\n", encoding="utf-8")
    (docs / "mixed.txt").write_text("生成AIの調達と利用\n", encoding="utf-8")
    reindex()

    data = search_text(indexed, "ai")

    assert set(names(data)) == {"ai.txt", "mixed.txt"}
    snippets = {r["name"]: r["match"]["snippet"] for r in data["results"]}
    assert snippets["ai.txt"] == "Rules for using <<AI>> in government."
    assert snippets["mixed.txt"] == "生成<<AI>>の調達と利用"
    # Japanese short terms still match inside longer words.
    assert names(search_text(indexed, "東京")) == ["contract.md"]
