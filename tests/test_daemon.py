import json
import threading
import time

import pytest

from query_any import cli, client
from query_any.gui.server import GuiServer
from query_any.index import embed_pending
from query_any.service import Service, ServiceError
from query_any.store import Store
from query_any.watch import Watcher
from test_semantic import FakeEmbedder, FakeReranker


def names(data):
    return [r["name"] for r in data["results"]]


@pytest.fixture
def service(config, docs, reindex):
    (docs / "memo.md").write_text("# メモ\n\n東京での検索エンジンの設計\n", encoding="utf-8")
    reindex()
    return Service(config, FakeEmbedder, lambda: FakeReranker("設計"))


def wait_for(condition, seconds=10):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.05)
    return False


def test_service_indexes_and_embeds_new_files(service, docs):
    assert service.status()["embedding"]["pending"] == 1
    (docs / "cat.md").write_text("吾輩は猫である。名前はまだ無い。", encoding="utf-8")

    result = service.index()

    assert result["reports"][0]["added"] == 1
    assert result["embedding"]["embedded"] == 2
    assert names(service.search("名前の無い猫", kind="hybrid"))[0] == "cat.md"
    assert service.search("設計", deep=True)["reranker"] == "fake-reranker"


def test_service_reports_what_it_cannot_do(service, tmp_path):
    with pytest.raises(ServiceError, match="qany index"):
        service.search("設計", kind="semantic")
    with pytest.raises(ServiceError, match="hybrid"):
        service.search("設計", kind="text", deep=True)
    with pytest.raises(ServiceError, match="not indexed"):
        service.get(str(tmp_path / "elsewhere.md"))
    with pytest.raises(ServiceError, match="no such source"):
        service.index(source="other")


def test_watcher_indexes_changes_without_being_asked(service, docs):
    indexed = []
    watcher = Watcher(service, delay=0.2, on_indexed=lambda source, result: indexed.append(source))
    watcher.start()
    try:
        time.sleep(0.5)  # let the observer settle before the change
        (docs / "new-report.md").write_text("四半期の売上の報告", encoding="utf-8")
        assert wait_for(lambda: names(service.search("売上", kind="text")) == ["new-report.md"])
        assert names(service.search("report", kind="name")) == ["new-report.md"]
        assert indexed and set(indexed) == {"docs"}

        (docs / "new-report.md").unlink()
        assert wait_for(lambda: names(service.search("売上", kind="text")) == [])
    finally:
        watcher.stop()


def test_watcher_ignores_the_index_files(service, config):
    watcher = Watcher(service)
    assert watcher.is_own_file(str(config.db_path))
    assert watcher.is_own_file(str(config.db_path) + "-wal")
    assert watcher.is_own_file(str(client.state_path(config)))
    assert not watcher.is_own_file(str(config.db_path.parent / "docs" / "memo.md"))


@pytest.fixture
def daemon(service, config):
    store = Store(config.db_path)
    embed_pending(store, FakeEmbedder())
    store.close()
    server = GuiServer(0, config=config, embedder_factory=FakeEmbedder, reranker_factory=lambda: FakeReranker("設計"))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    client.write_state(config, server.port, server.token)
    yield server
    client.clear_state(config)
    server.shutdown()
    server.server_close()


def test_client_reaches_the_daemon_through_the_state_file(daemon, config):
    assert oct(client.state_path(config).stat().st_mode & 0o777) == "0o600"

    reply = client.search(config, {"q": "検索エンジンの設計", "kind": "hybrid", "n": 5, "deep": "1"})

    assert reply["error"] is None
    assert names(reply["data"]) == ["memo.md"]
    assert reply["data"]["reranker"] == "fake-reranker"
    assert reply["command"] == "qany search '検索エンジンの設計' --kind hybrid --json -n 5 --deep"


def test_client_gives_up_quietly_without_a_daemon(config):
    assert client.search(config, {"q": "x", "kind": "hybrid"}) is None
    client.state_path(config).write_text(json.dumps({"port": 1, "token": "t", "pid": 0}), encoding="utf-8")
    assert client.search(config, {"q": "x", "kind": "hybrid"}, timeout=2) is None
    client.state_path(config).write_text("not json", encoding="utf-8")
    assert client.search(config, {"q": "x", "kind": "hybrid"}) is None


def test_cli_hybrid_search_uses_the_running_daemon(daemon, config, monkeypatch, capsys):
    monkeypatch.setenv("QANY_DB", str(config.db_path))
    monkeypatch.setenv("QANY_CONFIG", str(config.db_path.with_name("missing.toml")))

    def no_local_model(config):
        raise AssertionError("the CLI loaded a model although a daemon was running")

    monkeypatch.setattr("query_any.providers.embedding.get_embedder", no_local_model)

    assert cli.main(["search", "検索エンジンの設計", "--kind", "hybrid", "--json"]) == 0

    assert names(json.loads(capsys.readouterr().out)) == ["memo.md"]


def test_clearing_state_leaves_another_daemons_file(config):
    client.state_path(config).write_text(json.dumps({"port": 1, "token": "t", "pid": 0}), encoding="utf-8")
    client.clear_state(config)
    assert client.state_path(config).exists()
