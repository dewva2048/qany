import json
import threading
import urllib.error
import urllib.request

import pytest

from query_any.gui.server import GuiServer


@pytest.fixture
def gui(docs, reindex, config, monkeypatch):
    (docs / "memo.md").write_text("# メモ\n\n東京での検索エンジンの設計\n", encoding="utf-8")
    reindex()
    # The server runs the CLI as a subprocess, which finds the index through the environment.
    monkeypatch.setenv("QANY_DB", str(config.db_path))
    monkeypatch.setenv("QANY_CONFIG", str(config.db_path.with_name("missing.toml")))
    server = GuiServer(0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def call(server, path, *, token=True, host=None, body=None):
    request = urllib.request.Request(server.url.rstrip("/") + path, data=body)
    if token:
        request.add_header("X-Qany-Token", server.token)
    if host:
        request.add_header("Host", host)
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, response.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8")


def test_page_embeds_the_token(gui):
    status, page = call(gui, "/", token=False)
    assert status == 200
    assert gui.token in page
    assert "__QANY_TOKEN__" not in page


def test_search_relays_cli_output(gui):
    status, body = call(gui, "/api/search?q=%E6%A4%9C%E7%B4%A2%E3%82%A8%E3%83%B3%E3%82%B8%E3%83%B3&kind=text")
    payload = json.loads(body)
    assert status == 200
    assert payload["exit_code"] == 0
    assert payload["command"] == "qany search '検索エンジン' --kind text --json -n 20"
    assert [r["name"] for r in payload["data"]["results"]] == ["memo.md"]


def test_get_and_status(gui, docs):
    _, body = call(gui, "/api/get?path=" + urllib.request.quote(str(docs / "memo.md")) + "&lines=1-1")
    assert json.loads(body)["data"]["text"] == "# メモ"
    _, body = call(gui, "/api/status")
    assert json.loads(body)["data"]["files_by_status"] == {"ok": 1}


def test_cli_errors_are_reported(gui):
    _, body = call(gui, "/api/get?path=/no/such/file.md")
    payload = json.loads(body)
    assert payload["exit_code"] == 1
    assert payload["data"] is None
    assert "not indexed" in payload["error"]


def test_api_rejects_requests_without_token_or_from_other_hosts(gui):
    assert call(gui, "/api/status", token=False)[0] == 403
    assert call(gui, "/api/status", host="evil.example:80")[0] == 403
    assert call(gui, "/", token=False, host="evil.example:80")[0] == 403


def test_open_refuses_missing_paths(gui):
    body = json.dumps({"path": "/no/such/file.md"}).encode("utf-8")
    assert call(gui, "/api/open", body=body)[0] == 400
    assert call(gui, "/api/open", body=body, token=False)[0] == 403
