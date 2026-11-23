import json

import pytest

from query_any.config import Config
from query_any.index import embed_pending
from query_any.providers import embedding, onnx, rerank
from query_any.providers.embedding import AutoEmbedder, EmbeddingUnavailable
from query_any.providers.rerank import RerankUnavailable
from test_semantic import FakeEmbedder


class Counting(FakeEmbedder):
    def __init__(self, name="fake-model"):
        super().__init__(name)
        self.documents = 0

    def embed_documents(self, texts):
        self.documents += len(texts)
        return super().embed_documents(texts)


def config(tmp_path, **kwargs):
    return Config(db_path=tmp_path / "index.sqlite", **kwargs)


def test_auto_uses_pytorch_only_for_large_indexing_jobs(docs, store, reindex, monkeypatch):
    monkeypatch.setattr(embedding, "_BULK_CHUNKS", 3)
    fast, bulk = Counting(), Counting()
    auto = AutoEmbedder(fast, lambda: bulk)

    (docs / "a.md").write_text("最初の文書", encoding="utf-8")
    reindex()
    embed_pending(store, auto)
    assert (fast.documents, bulk.documents) == (1, 0)

    for i in range(3):
        (docs / f"b{i}.md").write_text(f"二つ目の文書 {i}", encoding="utf-8")
    reindex()
    embed_pending(store, auto)
    assert (fast.documents, bulk.documents) == (1, 3)

    assert auto.embed_query("文書") == fast.embed_query("文書")
    assert AutoEmbedder(fast, None).for_bulk(10_000) is not None


def test_onnx_explains_how_to_convert(tmp_path):
    with pytest.raises(EmbeddingUnavailable, match="qany model convert"):
        embedding.get_embedder(config(tmp_path, embedding_provider="onnx"))
    with pytest.raises(RerankUnavailable, match="qany model convert"):
        rerank.get_reranker(config(tmp_path, rerank_provider="onnx"))


def test_a_model_of_the_wrong_kind_is_refused(tmp_path):
    directory = onnx.model_dir("some/model")
    directory.mkdir(parents=True)
    (directory / "qany_model.json").write_text(json.dumps({"kind": "rerank"}), encoding="utf-8")
    with pytest.raises(EmbeddingUnavailable, match="not a embedding model"):
        onnx.OnnxEmbedder("some/model", 512, 8)


def test_auto_falls_back_to_pytorch_when_nothing_is_converted(tmp_path, monkeypatch):
    made = []
    monkeypatch.setattr(embedding, "LocalEmbedder", lambda *args: made.append(args) or "local")
    monkeypatch.setattr(embedding, "torch_installed", lambda: True)
    assert embedding.get_embedder(config(tmp_path)) == "local"
    assert made == [("cl-nagoya/ruri-v3-30m", 1024, 16)]

    monkeypatch.setattr(embedding, "torch_installed", lambda: False)
    with pytest.raises(EmbeddingUnavailable, match="qany model convert"):
        embedding.get_embedder(config(tmp_path))


def test_auto_reranks_with_pytorch_when_installed(tmp_path, monkeypatch):
    monkeypatch.setattr(rerank, "LocalReranker", lambda *args: "local")
    monkeypatch.setattr(rerank, "torch_installed", lambda: True)
    assert rerank.get_reranker(config(tmp_path)) == "local"
    monkeypatch.setattr(rerank, "torch_installed", lambda: False)
    with pytest.raises(RerankUnavailable, match="qany model convert"):
        rerank.get_reranker(config(tmp_path))


def test_status_says_whether_models_are_converted(tmp_path, store):
    from query_any.index import describe_index

    status = describe_index(store, config(tmp_path))
    assert (status["embedding"]["onnx"], status["rerank"]["onnx"]) == (False, False)
    directory = onnx.model_dir("cl-nagoya/ruri-v3-30m")
    directory.mkdir(parents=True)
    (directory / "qany_model.json").write_text("{}", encoding="utf-8")
    assert describe_index(store, config(tmp_path))["embedding"]["onnx"] is True
