import json
import threading
import urllib.request

import pytest

from query_any import cli, client, service, workspace
from query_any.config import load_config
from query_any.daemon import Daemon
from query_any.service import Hub, ServiceError
from test_semantic import FakeEmbedder


def run(capsys, *argv):
    """Run the CLI; returns (exit code, stdout, stderr)."""
    code = cli.main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def names(out):
    return [r["name"] for r in json.loads(out)["results"]]


@pytest.fixture
def two(tmp_path, capsys):
    """Workspaces `default` and `work`, each with one folder holding one distinct file."""
    for name, text in (("default", "庭の植物の手入れ"), ("work", "四半期の売上の報告")):
        folder = tmp_path / f"{name}-docs"
        folder.mkdir()
        (folder / f"{name}.md").write_text(text, encoding="utf-8")
        if name != "default":
            assert run(capsys, "workspace", "create", name)[0] == 0
        assert run(capsys, "-w", name, "source", "add", str(folder))[0] == 0
        assert run(capsys, "-w", name, "index", "--no-embed")[0] == 0
    return tmp_path


def test_the_default_workspace_is_the_index_that_was_always_there(tmp_path):
    chosen = workspace.resolve()
    assert (chosen.name, chosen.db_path) == ("default", tmp_path / "index.sqlite")
    assert workspace.names() == ["default"]
    assert load_config().workspace == "default"


def test_each_workspace_has_its_own_sources_and_index(two, capsys):
    assert names(run(capsys, "search", "売上", "--json")[1]) == []
    assert names(run(capsys, "-w", "work", "search", "売上", "--json")[1]) == ["work.md"]
    assert names(run(capsys, "search", "-w", "work", "売上", "--json")[1]) == ["work.md"]
    assert names(run(capsys, "search", "植物", "--json")[1]) == ["default.md"]
    assert workspace.Workspace("work").db_path == two / "workspaces" / "work" / "index.sqlite"
    status = json.loads(run(capsys, "-w", "work", "status", "--json")[1])
    assert (status["workspace"], [s["name"] for s in status["sources"]]) == ("work", ["work-docs"])


def test_selection_order(two, capsys, monkeypatch, tmp_path):
    project = tmp_path / "project" / "sub"
    project.mkdir(parents=True)

    def current():
        return json.loads(run(capsys, "workspace", "current", "--json")[1])

    assert current()["name"] == "default"

    run(capsys, "workspace", "create", "home")
    assert run(capsys, "workspace", "use", "home")[0] == 0
    assert current()["name"] == "home"

    monkeypatch.chdir(project.parent)
    assert run(capsys, "workspace", "link", "work")[0] == 0
    monkeypatch.chdir(project)
    assert current()["name"] == "work"
    assert ".qany" in current()["reason"]

    monkeypatch.setenv("QANY_WORKSPACE", "default")
    assert current()["name"] == "default"
    assert names(run(capsys, "-w", "work", "search", "売上", "--json")[1]) == ["work.md"]


def test_unknown_workspaces_are_errors_not_fallbacks(two, capsys, monkeypatch):
    code, _, err = run(capsys, "-w", "nope", "search", "x")
    assert code == 1 and "no such workspace: nope" in err
    monkeypatch.setenv("QANY_WORKSPACE", "nope")
    code, _, err = run(capsys, "status")
    assert code == 1 and "QANY_WORKSPACE" in err
    code, _, err = run(capsys, "workspace", "create", "Bad Name")
    assert code == 1 and "invalid workspace name" in err
    code, _, err = run(capsys, "workspace", "create", "work")
    assert code == 1 and "already exists" in err


def test_list_marks_the_one_in_effect(two, capsys):
    out = json.loads(run(capsys, "-w", "work", "workspace", "list", "--json")[1])
    rows = {r["name"]: r for r in out["workspaces"]}
    assert set(rows) == {"default", "work"}
    assert (rows["work"]["sources"], rows["work"]["files"]) == (1, 1)
    assert rows["default"]["current"] is True
    text = run(capsys, "workspace", "list")[1]
    assert "* default" in text and "  work" in text


def test_search_names_the_workspace_once_there_are_several(two, capsys):
    out = run(capsys, "-w", "work", "search", "売上")[1]
    assert "[workspace: work]" in out


def test_rename_and_remove(two, capsys):
    run(capsys, "workspace", "use", "work")
    assert run(capsys, "workspace", "rename", "work", "office")[0] == 0
    assert workspace.names() == ["default", "office"]
    assert workspace.global_default().name == "office"
    assert names(run(capsys, "search", "売上", "--json")[1]) == ["work.md"]

    code, _, err = run(capsys, "workspace", "remove", "office")
    assert code == 1 and "--yes" in err
    assert run(capsys, "workspace", "remove", "office", "--yes")[0] == 0
    assert workspace.names() == ["default"]
    assert workspace.global_default().name == "default"
    assert (two / "work-docs" / "work.md").exists()
    code, _, err = run(capsys, "workspace", "remove", "default", "--yes")
    assert code == 1 and "cannot be removed" in err


def test_a_workspace_config_overrides_the_global_one(two, tmp_path, monkeypatch):
    global_config = tmp_path / "config.toml"
    global_config.write_text('[embedding]\nmodel = "global-model"\nbatch = 4\n', encoding="utf-8")
    monkeypatch.setenv("QANY_CONFIG", str(global_config))
    workspace.Workspace("work").config_path.write_text('[embedding]\nmodel = "work-model"\n', encoding="utf-8")

    assert load_config(workspace.Workspace("default")).embedding_model == "global-model"
    work = load_config(workspace.Workspace("work"))
    assert (work.embedding_model, work.embedding_batch) == ("work-model", 4)


def test_qany_db_stands_outside_the_workspaces(two, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("QANY_DB", str(tmp_path / "elsewhere.sqlite"))
    config = load_config()
    assert (config.workspace, config.db_path) == (None, tmp_path / "elsewhere.sqlite")
    assert names(run(capsys, "search", "植物", "--json")[1]) == []


@pytest.fixture
def daemon(two):
    server = Daemon(0, Hub())
    server.initial = "default"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    client.write_state(server.port, server.token)
    yield server
    client.clear_state()
    server.shutdown()
    server.server_close()


def api(server, path, body=None):
    request = urllib.request.Request(
        server.url.rstrip("/") + path,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"X-Qany-Token": server.token},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def test_one_daemon_answers_for_every_workspace(daemon):
    def search(query, workspace_name=None):
        suffix = f"&workspace={workspace_name}" if workspace_name else ""
        return api(daemon, f"/api/search?kind=text&q={urllib.request.quote(query)}{suffix}")

    assert names(json.dumps(search("売上", "work")["data"])) == ["work.md"]
    assert search("売上", "work")["command"].startswith("qany -w work search ")
    assert names(json.dumps(search("売上")["data"])) == []
    assert search("売上", "nope")["error"].startswith("no such workspace: nope")

    listing = api(daemon, "/api/workspaces")
    assert listing == {"workspaces": ["default", "work"], "default": "default", "initial": "default"}

    assert api(daemon, "/api/workspaces/use", {"name": "work"})["data"]["default"] == "work"
    assert names(json.dumps(search("売上")["data"])) == ["work.md"]
    assert api(daemon, "/api/status?workspace=default")["data"]["workspace"] == "default"


def test_workspaces_with_the_same_model_share_it(two):
    hub = Hub()
    assert hub.get("default").embedder is hub.get("work").embedder
    assert hub.get("work") is hub.get("work")
    with pytest.raises(ServiceError, match="no such workspace"):
        hub.get("nope")


def test_the_cli_tells_the_daemon_which_workspace(daemon, capsys, monkeypatch):
    seen = []
    original = client.search

    def spy(params, timeout=120):
        seen.append(params["workspace"])
        return original(params, timeout)

    monkeypatch.setattr(client, "search", spy)
    monkeypatch.setattr(service, "get_embedder", lambda config: FakeEmbedder())
    code, _, err = run(capsys, "-w", "work", "search", "売上", "--kind", "semantic")
    assert seen == ["work"]
    assert code == 1 and "qany index" in err


def test_the_mcp_server_is_pinned_to_its_workspace(two):
    import anyio
    from mcp import Client

    from query_any.mcp_server import build_server
    from query_any.service import Service

    server = build_server(Service(load_config(workspace.resolve("work"))))

    async def run_tools():
        async with Client(server) as mcp_client:
            status = (await mcp_client.call_tool("status", {})).structured_content
            found = (await mcp_client.call_tool("search", {"query": "売上", "kind": "text"})).structured_content
            other = (await mcp_client.call_tool("search", {"query": "植物", "kind": "text"})).structured_content
            tools = (await mcp_client.list_tools()).tools
            return status, found, other, tools

    status, found, other, tools = anyio.run(run_tools)
    assert status["workspace"] == "work"
    assert [r["name"] for r in found["results"]] == ["work.md"]
    assert other["results"] == []
    search_tool = next(t for t in tools if t.name == "search")
    assert "workspace" not in search_tool.input_schema["properties"]
