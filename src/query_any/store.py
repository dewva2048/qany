from __future__ import annotations

import re
import sqlite3
import time
from pathlib import Path

import sqlite_vec

_WORD_PATTERNS: dict[str, re.Pattern] = {}


def _has_word(text: str, term: str) -> bool:
    """SQL function: does `text` contain `term` as a whole alphanumeric word (ignoring case)?"""
    pattern = _WORD_PATTERNS.get(term)
    if pattern is None:
        pattern = _WORD_PATTERNS[term] = re.compile(
            rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9])", re.IGNORECASE
        )
    return pattern.search(text) is not None


SCHEMA_VERSION = "1"
# Shrinking rewrites the whole file, so it only runs when this share of it is unused.
_VACUUM_FREE_RATIO = 0.3

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sources (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    path TEXT NOT NULL UNIQUE,
    added_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS files (
    id INTEGER PRIMARY KEY,
    source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    path TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL,
    ext TEXT NOT NULL,
    size INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL,
    hash TEXT NOT NULL,
    status TEXT NOT NULL,
    extractor TEXT NOT NULL,
    error TEXT,
    indexed_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS files_source ON files(source_id);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    text TEXT NOT NULL,
    page INTEGER,
    line_start INTEGER NOT NULL,
    line_end INTEGER NOT NULL,
    heading TEXT
);
CREATE INDEX IF NOT EXISTS chunks_file ON chunks(file_id, seq);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text, content='chunks', content_rowid='id', tokenize='trigram'
);
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;
"""


class Store:
    def __init__(self, db_path: Path | str):
        if str(db_path) != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(db_path))
        self.db.row_factory = sqlite3.Row
        # chunks_vec is a sqlite-vec table, and the trigger that cleans it up fires on
        # every chunk delete, so the extension must be loaded on every connection.
        self.db.enable_load_extension(True)
        sqlite_vec.load(self.db)
        self.db.enable_load_extension(False)
        self.db.create_function("qany_has_word", 2, _has_word, deterministic=True)
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.execute("PRAGMA journal_mode = WAL")
        self.db.executescript(SCHEMA)
        self.db.execute(
            "INSERT OR IGNORE INTO meta(key, value) VALUES ('schema_version', ?)",
            (SCHEMA_VERSION,),
        )
        self.db.commit()

    def close(self) -> None:
        self.db.close()

    def commit(self) -> None:
        self.db.commit()

    # sources

    def add_source(self, name: str, path: str) -> None:
        self.db.execute(
            "INSERT INTO sources(name, path, added_at) VALUES (?, ?, ?)",
            (name, path, time.time()),
        )
        self.db.commit()

    def remove_source(self, name_or_path: str) -> bool:
        cur = self.db.execute(
            "DELETE FROM sources WHERE name = ? OR path = ?", (name_or_path, name_or_path)
        )
        self.db.commit()
        return cur.rowcount > 0

    def list_sources(self) -> list[sqlite3.Row]:
        return self.db.execute(
            """SELECT s.*, COUNT(f.id) AS file_count
               FROM sources s LEFT JOIN files f ON f.source_id = s.id
               GROUP BY s.id ORDER BY s.name"""
        ).fetchall()

    # files

    def get_file(self, path: str) -> sqlite3.Row | None:
        return self.db.execute("SELECT * FROM files WHERE path = ?", (path,)).fetchone()

    def file_paths(self, source_id: int) -> set[str]:
        rows = self.db.execute("SELECT path FROM files WHERE source_id = ?", (source_id,))
        return {r["path"] for r in rows}

    def touch_file(self, file_id: int, size: int, mtime_ns: int) -> None:
        self.db.execute(
            "UPDATE files SET size = ?, mtime_ns = ? WHERE id = ?", (size, mtime_ns, file_id)
        )

    def delete_file(self, path: str) -> None:
        self.db.execute("DELETE FROM files WHERE path = ?", (path,))

    def replace_file(
        self,
        *,
        source_id: int,
        path: str,
        name: str,
        ext: str,
        size: int,
        mtime_ns: int,
        hash: str,
        status: str,
        extractor: str,
        error: str | None,
        chunks: list,
    ) -> None:
        self.delete_file(path)
        cur = self.db.execute(
            """INSERT INTO files(source_id, path, name, ext, size, mtime_ns, hash,
                                 status, extractor, error, indexed_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (source_id, path, name, ext, size, mtime_ns, hash, status, extractor, error, time.time()),
        )
        file_id = cur.lastrowid
        self.db.executemany(
            """INSERT INTO chunks(file_id, seq, text, page, line_start, line_end, heading)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            [
                (file_id, seq, c.text, c.page, c.line_start, c.line_end, c.heading)
                for seq, c in enumerate(chunks)
            ],
        )

    def file_chunks(self, file_id: int) -> list[sqlite3.Row]:
        return self.db.execute(
            "SELECT * FROM chunks WHERE file_id = ? ORDER BY seq", (file_id,)
        ).fetchall()

    # vectors

    def vector_model(self) -> tuple[str, int] | None:
        """The embedding model the stored vectors were made with, and its dimensions."""
        rows = dict(
            self.db.execute("SELECT key, value FROM meta WHERE key LIKE 'embedding_%'").fetchall()
        )
        if "embedding_model" not in rows:
            return None
        return rows["embedding_model"], int(rows["embedding_dimensions"])

    def init_vectors(self, model: str, dimensions: int) -> bool:
        """Prepare vector storage for `model`. Returns True if existing vectors were discarded,
        which happens when the model changed: vectors of different models are not comparable."""
        current = self.vector_model()
        if current == (model, dimensions):
            return False
        self.db.execute("DROP TRIGGER IF EXISTS chunks_vec_ad")
        self.db.execute("DROP TABLE IF EXISTS chunks_vec")
        self.db.execute(
            f"CREATE VIRTUAL TABLE chunks_vec USING vec0(embedding float[{int(dimensions)}] distance_metric=cosine)"
        )
        self.db.execute(
            """CREATE TRIGGER chunks_vec_ad AFTER DELETE ON chunks BEGIN
                   DELETE FROM chunks_vec WHERE rowid = old.id;
               END"""
        )
        self.db.executemany(
            "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
            [("embedding_model", model), ("embedding_dimensions", str(dimensions))],
        )
        self.db.commit()
        return current is not None

    def pending_vectors(self, limit: int | None = None) -> list[sqlite3.Row]:
        """Chunks that have no vector yet, with what is needed to build their embedding text."""
        sql = """SELECT c.id, c.text, c.heading, f.name
                 FROM chunks c JOIN files f ON f.id = c.file_id
                 WHERE c.id NOT IN (SELECT rowid FROM chunks_vec)
                 ORDER BY c.id"""
        if limit is not None:
            sql += f" LIMIT {int(limit)}"
        return self.db.execute(sql).fetchall()

    def add_vectors(self, vectors: list[tuple[int, bytes]]) -> None:
        self.db.executemany("INSERT INTO chunks_vec(rowid, embedding) VALUES (?, ?)", vectors)

    def vector_counts(self) -> tuple[int, int]:
        """Return (chunks with a vector, chunks without one)."""
        chunks = self.db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        if self.vector_model() is None:
            return 0, chunks
        stored = self.db.execute("SELECT COUNT(*) FROM chunks_vec").fetchone()[0]
        return stored, chunks - stored

    def nearest_chunks(self, vector: bytes, k: int) -> list[tuple[int, float]]:
        """Return (chunk id, cosine distance) of the k nearest vectors."""
        # The distance is NULL when either vector has zero length; treat that as unrelated.
        return [
            (r[0], r[1] if r[1] is not None else 1.0)
            for r in self.db.execute(
                "SELECT rowid, distance FROM chunks_vec WHERE embedding MATCH ? AND k = ?",
                (vector, k),
            )
        ]

    def compact(self) -> None:
        """Merge the full-text index, dropping the delete markers left by replaced chunks.

        Without this the index roughly doubles after a full re-index. When much of the
        file is left unused afterwards, it is also shrunk.
        """
        self.db.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('optimize')")
        self.db.commit()
        pages = self.db.execute("PRAGMA page_count").fetchone()[0]
        free = self.db.execute("PRAGMA freelist_count").fetchone()[0]
        if pages and free / pages > _VACUUM_FREE_RATIO:
            self.db.execute("VACUUM")
            self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    def stats(self) -> dict:
        by_status = {
            r["status"]: r["n"]
            for r in self.db.execute("SELECT status, COUNT(*) AS n FROM files GROUP BY status")
        }
        by_ext = {
            r["ext"]: r["n"]
            for r in self.db.execute(
                "SELECT ext, COUNT(*) AS n FROM files GROUP BY ext ORDER BY n DESC"
            )
        }
        chunks = self.db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        return {"files_by_status": by_status, "files_by_ext": by_ext, "chunks": chunks}

    def failed_files(self, limit: int = 50) -> list[sqlite3.Row]:
        return self.db.execute(
            "SELECT path, error FROM files WHERE status = 'failed' ORDER BY path LIMIT ?",
            (limit,),
        ).fetchall()
