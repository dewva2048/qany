import pytest

from query_any.config import Config
from query_any.index import index_source
from query_any.store import Store


@pytest.fixture
def config(tmp_path):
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
