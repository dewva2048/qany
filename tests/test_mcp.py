import anyio
import pytest
from mcp import Client

from query_any.index import embed_pending
from query_any.mcp_server import build_server
from query_any.service import Service
from query_any.providers.embedding import EmbeddingUnavailable
from query_any.providers.rerank import RerankUnavailable
from test_semantic import FakeEmbedder, FakeReranker


@pytest.fixture
def corpus(docs, store, reindex):
    (docs / "cat.md").write_text("# 猫\n\n吾輩は猫である。名前はまだ無い。\n", encoding="utf-8")
    (docs / "dog.md").write_text("# 犬\n\n犬は散歩が好きで、公園を走り回る。\n", encoding="utf-8")
    (docs / "long.txt").write_text("\n".join(f"line {i} of the log" for i in range(1, 201)), encoding="utf-8")
    reindex()
    return docs


def call(config, tool, arguments=None, embedder_factory=FakeEmbedder, reranker_factory=None):
    """Call one tool through the MCP protocol, in-process. Returns (is_error, payload)."""
    server = build_server(Service(config, embedder_factory, reranker_factory))

    async def run():
        async with Client(server) as client:
            result = await client.call_tool(tool, arguments or {})
            if result.is_error:
                return True, result.content[0].text
            return False, result.structured_content

    return anyio.run(run)


def names(data):
    return [r["name"] for r in data["results"]]


def test_lists_the_four_tools_with_descriptions(config):
    server = build_server(Service(config, FakeEmbedder))

    async def run():
        async with Client(server) as client:
            return (await client.list_tools()).tools

    tools = {t.name: t for t in anyio.run(run)}
    assert set(tools) == {"search", "find_files", "get", "status"}
    assert all(t.description for t in tools.values())
    assert tools["search"].input_schema["required"] == ["query"]


def test_search_defaults_to_hybrid(config, corpus, store):
    embed_pending(store, FakeEmbedder())
    is_error, data = call(config, "search", {"query": "吾輩は猫である"})
    assert not is_error
    assert data["kind"] == "hybrid"
    assert names(data)[0] == "cat.md"
    assert "note" not in data


def test_search_text_filters_by_extension(config, corpus):
    is_error, data = call(config, "search", {"query": "log", "kind": "text", "extensions": ["md"]})
    assert not is_error
    assert names(data) == []
    _, data = call(config, "search", {"query": "log", "kind": "text", "limit": 1000})
    assert names(data) == ["long.txt"]


def test_hybrid_falls_back_to_text_without_vectors(config, corpus):
    is_error, data = call(config, "search", {"query": "猫である"})
    assert not is_error
    assert data["kind"] == "text"
    assert names(data) == ["cat.md"]
    assert "text matches only" in data["note"]


def test_hybrid_falls_back_to_text_without_a_model(config, corpus):
    def unavailable():
        raise EmbeddingUnavailable("no model installed")

    is_error, data = call(config, "search", {"query": "猫である"}, embedder_factory=unavailable)
    assert not is_error
    assert names(data) == ["cat.md"]
    assert "no model installed" in data["note"]


def test_semantic_search_without_vectors_is_an_error(config, corpus):
    is_error, message = call(config, "search", {"query": "猫", "kind": "semantic"})
    assert is_error
    assert "semantic search is unavailable" in message


def test_the_model_is_loaded_once(config, corpus, store):
    embed_pending(store, FakeEmbedder())
    loads = []

    def factory():
        loads.append(1)
        return FakeEmbedder()

    server = build_server(Service(config, factory))

    async def run():
        async with Client(server) as client:
            for query in ("猫", "犬", "散歩"):
                await client.call_tool("search", {"query": query})

    anyio.run(run)
    assert len(loads) == 1


def test_get_reads_a_line_range(config, corpus):
    path = str(corpus / "long.txt")
    is_error, data = call(config, "get", {"path": path, "line_start": 3, "line_end": 4})
    assert not is_error
    assert data["text"] == "line 3 of the log\nline 4 of the log"
    assert data["truncated"] is False


def test_get_pages_through_long_text(config, corpus):
    path = str(corpus / "long.txt")
    _, whole = call(config, "get", {"path": path})
    _, first = call(config, "get", {"path": path, "max_chars": 100})
    assert first["truncated"] is True
    assert first["total_chars"] == len(whole["text"])
    _, rest = call(config, "get", {"path": path, "offset": first["next_offset"]})
    assert rest["truncated"] is False
    assert first["text"] + rest["text"] == whole["text"]


def test_get_reports_files_outside_the_index(config, corpus, tmp_path):
    is_error, message = call(config, "get", {"path": str(tmp_path / "elsewhere.txt")})
    assert is_error
    assert "not indexed" in message
    is_error, message = call(config, "get", {"path": str(corpus / "cat.md"), "page": 1, "line_start": 1})
    assert is_error
    assert "not both" in message


def test_status_lists_sources(config, corpus):
    is_error, data = call(config, "status")
    assert not is_error
    assert [s["name"] for s in data["sources"]] == ["docs"]
    assert data["sources"][0]["files"] == 3
    assert data["embedding"]["pending"] > 0


def test_find_files_stays_inside_the_sources(config, corpus, tmp_path):
    (tmp_path / "long-outside.txt").write_text("x", encoding="utf-8")
    is_error, data = call(config, "find_files", {"query": "long"})
    assert not is_error
    assert names(data) == ["long.txt"]
    _, data = call(config, "find_files", {"query": "long", "directory": str(tmp_path / "nowhere")})
    assert names(data) == []


def test_deep_search_reranks_and_falls_back_without_a_model(config, corpus, store):
    embed_pending(store, FakeEmbedder())
    arguments = {"query": "吾輩は猫である", "deep": True}

    is_error, data = call(config, "search", arguments, reranker_factory=lambda: FakeReranker("吾輩"))
    assert not is_error
    assert data["reranker"] == "fake-reranker"
    assert data["results"][0]["ranks"]["rerank"] == 1

    def unavailable():
        raise RerankUnavailable("no reranker installed")

    is_error, data = call(config, "search", arguments, reranker_factory=unavailable)
    assert not is_error
    assert data["reranker"] is None
    assert names(data)[0] == "cat.md"
    assert "no reranker installed" in data["note"]
