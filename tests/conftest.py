import pytest

from query_any.config import Config
from query_any.index import index_source
from query_any.store import Store


@pytest.fixture(autouse=True)
def isolated_data_dir(tmp_path, monkeypatch):
    """No test reads or writes the real indexes, workspaces or daemon state."""
    monkeypatch.setenv("QANY_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("QANY_CONFIG", str(tmp_path / "missing.toml"))
    monkeypatch.delenv("QANY_WORKSPACE", raising=False)
    monkeypatch.delenv("QANY_DB", raising=False)


@pytest.fixture
def config(tmp_path):
    # The same file the default workspace resolves to under the isolated data dir.
    return Config(db_path=tmp_path / "index.sqlite", chunk_max_chars=200)


@pytest.fixture
def docs(tmp_path):
    root = tmp_path / "docs"
    root.mkdir()
    return root


@pytest.fixture
def store(config):
    store = Store(config.db_path)
    yield store
    store.close()


@pytest.fixture
def reindex(store, config, docs):
    store.add_source("docs", str(docs))

    def run(**kwargs):
        source = store.list_sources()[0]
        return index_source(store, source, config, **kwargs)

    return run
