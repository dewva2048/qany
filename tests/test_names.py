from query_any import names


def test_build_query_escapes_spotlight_syntax():
    assert names.build_query(["report"]) == 'kMDItemFSName == "*report*"cd'
    assert names.build_query(['a"b', "c*d"]) == (
        'kMDItemFSName == "*a\\"b*"cd && kMDItemFSName == "*c\\*d*"cd'
    )


def test_rank_prefers_exact_then_prefix_then_substring_and_drops_noise():
    paths = [
        "/data/my-design-notes.md",
        "/data/design.md",
        "/data/designs.md",
        "/data/node_modules/pkg/design.md",
        "/data/.cache/design.md",
        "/Users/someone/Library/Caches/design.md",
    ]
    ranked = [path for _, path in names.rank(paths, ["design"])]
    assert ranked == ["/data/design.md", "/data/designs.md", "/data/my-design-notes.md"]
    assert len(names.rank(paths, ["design"], include_noise=True)) == 6


def test_search_names_returns_cli_shaped_results(tmp_path, monkeypatch):
    report = tmp_path / "年次報告.pdf"
    report.write_bytes(b"x" * 10)
    folder = tmp_path / "報告フォルダ"
    folder.mkdir()
    gone = tmp_path / "報告_deleted.txt"
    monkeypatch.setattr(names, "_run_mdfind", lambda query, only_in: [str(report), str(folder), str(gone)])

    data = names.search_names("報告")

    assert data["kind"] == "name"
    by_name = {r["name"]: r for r in data["results"]}
    assert set(by_name) == {"年次報告.pdf", "報告フォルダ"}
    assert by_name["年次報告.pdf"]["match"]["snippet"] == "年次<<報告>>.pdf"
    assert (by_name["年次報告.pdf"]["ext"], by_name["年次報告.pdf"]["size"]) == ("pdf", 10)
    assert by_name["報告フォルダ"]["is_dir"] is True

    assert [r["name"] for r in names.search_names("報告", exts=["pdf"])["results"]] == ["年次報告.pdf"]
    assert names.search_names("")["results"] == []
