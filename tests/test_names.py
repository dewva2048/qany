from pathlib import Path

from query_any.names import search_names


def names(data):
    return [r["name"] for r in data["results"]]


def make_tree(docs):
    (docs / "design.md").write_text("設計", encoding="utf-8")
    (docs / "designs.md").write_text("設計集", encoding="utf-8")
    (docs / "my-design-notes.md").write_text("メモ", encoding="utf-8")
    (docs / "年次報告.pdf").write_bytes(b"x" * 10)
    (docs / "photo.heic").write_bytes(b"x" * 7)
    (docs / "報告フォルダ").mkdir()
    (docs / "報告フォルダ" / "Q3 Report.xlsx").write_bytes(b"x")
    (docs / "node_modules").mkdir()
    (docs / "node_modules" / "design.md").write_text("x", encoding="utf-8")
    (docs / ".hidden-design.md").write_text("x", encoding="utf-8")


def test_ranks_exact_then_prefix_then_substring(docs, store, reindex):
    make_tree(docs)
    reindex()
    assert names(search_names(store, "design")) == ["design.md", "designs.md", "my-design-notes.md"]
    assert names(search_names(store, "DESIGN notes")) == ["my-design-notes.md"]


def test_finds_folders_and_files_whose_contents_are_not_indexed(docs, store, reindex):
    make_tree(docs)
    reindex()
    data = search_names(store, "報告")
    by_name = {r["name"]: r for r in data["results"]}
    assert set(by_name) == {"年次報告.pdf", "報告フォルダ"}
    assert by_name["年次報告.pdf"]["match"]["snippet"] == "年次<<報告>>.pdf"
    assert (by_name["年次報告.pdf"]["ext"], by_name["年次報告.pdf"]["size"]) == ("pdf", 10)
    assert by_name["年次報告.pdf"]["source"] == "docs"
    assert by_name["報告フォルダ"]["is_dir"] is True
    assert names(search_names(store, "photo")) == ["photo.heic"]
    assert data["kind"] == "name"


def test_short_terms_and_filters(docs, store, reindex):
    make_tree(docs)
    reindex()
    assert names(search_names(store, "q3")) == ["Q3 Report.xlsx"]
    assert names(search_names(store, "報告", exts=["pdf"])) == ["年次報告.pdf"]
    assert names(search_names(store, "report", only_in=str(docs / "報告フォルダ"))) == ["Q3 Report.xlsx"]
    assert names(search_names(store, "design", only_in=str(docs / "報告フォルダ"))) == []
    assert names(search_names(store, "design", source="other")) == []
    assert names(search_names(store, "")) == []
    assert names(search_names(store, 'de"sign')) == []


def test_never_reaches_outside_the_sources(docs, store, reindex, tmp_path):
    make_tree(docs)
    (tmp_path / "outside-design.md").write_text("x", encoding="utf-8")
    reindex()
    paths = [r["path"] for r in search_names(store, "design", limit=50)["results"]]
    assert paths and all(Path(p).is_relative_to(docs) for p in paths)


def test_follows_the_disk_after_reindexing(docs, store, reindex):
    make_tree(docs)
    reindex()
    (docs / "design.md").unlink()
    assert "design.md" not in names(search_names(store, "design"))
    (docs / "redesign.txt").write_text("x", encoding="utf-8")
    reindex()
    assert names(search_names(store, "design")) == ["designs.md", "redesign.txt", "my-design-notes.md"]


def test_names_only_source_indexes_no_contents(docs, store, config, tmp_path):
    from query_any.index import index_source
    from query_any.search import search_text

    wide = tmp_path / "wide"
    wide.mkdir()
    (wide / "budget.md").write_text("予算の計画", encoding="utf-8")
    store.add_source("wide", str(wide), "names")
    source = store.list_sources()[0]

    report = index_source(store, source, config)

    assert (report.names, report.added) == (1, 0)
    assert names(search_names(store, "budget")) == ["budget.md"]
    assert search_text(store, "予算")["results"] == []
    store.remove_source("wide")
    assert names(search_names(store, "budget")) == []
