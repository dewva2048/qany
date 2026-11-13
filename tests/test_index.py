import os


def statuses(store):
    return {r["name"]: r["status"] for r in store.db.execute("SELECT name, status FROM files")}


def test_indexes_supported_files_and_skips_excluded(docs, store, reindex):
    (docs / "a.md").write_text("# メモ\n\n本文", encoding="utf-8")
    (docs / "sjis.txt").write_bytes("シフトJISの本文".encode("cp932"))
    (docs / "image.png").write_bytes(b"\x89PNG")
    (docs / "binary.txt").write_bytes(b"\x00\x01\x02")
    (docs / "blank.md").write_text("\n\n", encoding="utf-8")
    (docs / ".hidden.md").write_text("hidden", encoding="utf-8")
    (docs / "node_modules").mkdir()
    (docs / "node_modules" / "pkg.md").write_text("dependency", encoding="utf-8")
    (docs / "sub" / "private").mkdir(parents=True)
    (docs / "sub" / ".gitignore").write_text("private/\n", encoding="utf-8")
    (docs / "sub" / "private" / "secret.md").write_text("secret", encoding="utf-8")
    (docs / "sub" / "kept.md").write_text("kept", encoding="utf-8")

    report = reindex()

    assert statuses(store) == {
        "a.md": "ok",
        "sjis.txt": "ok",
        "binary.txt": "failed",
        "blank.md": "empty",
        "kept.md": "ok",
    }
    assert (report.added, report.failed, report.empty) == (5, 1, 1)
    text = store.db.execute(
        "SELECT c.text FROM chunks c JOIN files f ON f.id = c.file_id WHERE f.name = 'sjis.txt'"
    ).fetchone()[0]
    assert text == "シフトJISの本文"


def test_reindex_only_touches_changed_files(docs, store, reindex):
    a, b, c = docs / "a.md", docs / "b.md", docs / "c.md"
    for path in (a, b, c):
        path.write_text(f"content of {path.name}", encoding="utf-8")
    reindex()

    report = reindex()
    assert (report.added, report.updated, report.unchanged, report.removed) == (0, 0, 3, 0)

    a.write_text("new content", encoding="utf-8")
    stat = b.stat()
    os.utime(b, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))  # touched, same bytes
    c.unlink()
    report = reindex()

    assert (report.added, report.updated, report.unchanged, report.removed) == (0, 1, 1, 1)
    assert statuses(store) == {"a.md": "ok", "b.md": "ok"}
    texts = [r[0] for r in store.db.execute("SELECT text FROM chunks ORDER BY text")]
    assert texts == ["content of b.md", "new content"]
    hits = store.db.execute(
        "SELECT COUNT(*) FROM chunks_fts WHERE chunks_fts MATCH '\"content of\"'"
    ).fetchone()[0]
    assert hits == 1


def test_full_reindex_reextracts_everything(docs, reindex):
    (docs / "a.md").write_text("content", encoding="utf-8")
    reindex()
    report = reindex(full=True)
    assert (report.updated, report.unchanged) == (1, 0)


def test_removing_source_drops_its_index(docs, store, reindex):
    (docs / "a.md").write_text("content", encoding="utf-8")
    reindex()
    assert store.remove_source("docs")
    assert store.stats() == {"files_by_status": {}, "files_by_ext": {}, "chunks": 0, "names": 0}
    assert store.db.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0] == 0


def test_html_is_decoded_with_its_declared_charset(docs, store, reindex):
    page = '<html><head><meta charset="Shift_JIS"><title>題名</title></head><body><p>東京の検索</p></body></html>'
    (docs / "sjis.html").write_bytes(page.encode("cp932"))
    (docs / "utf8.html").write_bytes(page.replace("Shift_JIS", "utf-8").encode("utf-8"))
    reindex()
    rows = store.db.execute("SELECT text FROM chunks").fetchall()
    assert len(rows) == 2
    assert all("東京の検索" in r["text"] for r in rows)


def test_new_extractor_version_reextracts_unchanged_files(docs, store, reindex):
    (docs / "a.md").write_text("content", encoding="utf-8")
    reindex()
    store.db.execute("UPDATE files SET extractor = 'markdown@0'")
    store.commit()

    report = reindex()

    assert (report.updated, report.unchanged) == (1, 0)
    assert store.get_file(str(docs / "a.md"))["extractor"] == "markdown@1"


def test_full_reindex_does_not_grow_the_database(docs, store, reindex, config):
    for i in range(40):
        (docs / f"{i}.md").write_text(f"文書{i} " + "検索エンジンの設計について述べる。" * 200, encoding="utf-8")
    reindex()
    store.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    baseline = config.db_path.stat().st_size

    reindex(full=True)
    reindex(full=True)

    assert config.db_path.stat().st_size <= baseline * 1.3
