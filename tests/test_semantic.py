import hashlib
import math
import struct

import pytest

from query_any.index import embed_pending, embedding_text
from query_any.search import NoVectors, search_hybrid, search_semantic


class FakeEmbedder:
    """Deterministic stand-in for a model: texts sharing character bigrams get close vectors."""

    dimensions = 64

    def __init__(self, name="fake-model"):
        self.name = name

    def _vector(self, text: str) -> bytes:
        values = [0.0] * self.dimensions
        for a, b in zip(text, text[1:]):
            digest = hashlib.md5((a + b).encode("utf-8")).digest()
            values[digest[0] % self.dimensions] += 1.0
        norm = math.sqrt(sum(v * v for v in values)) or 1.0
        return struct.pack(f"<{self.dimensions}f", *(v / norm for v in values))

    def embed_documents(self, texts):
        return [self._vector(t) for t in texts]

    def embed_query(self, text):
        return self._vector(text)


@pytest.fixture
def embedder():
    return FakeEmbedder()


@pytest.fixture
def indexed(docs, store, reindex, embedder):
    (docs / "cat.md").write_text("# 猫\n\n吾輩は猫である。名前はまだ無い。\n", encoding="utf-8")
    (docs / "dog.md").write_text("# 犬\n\n犬は散歩が好きで、公園を走り回る。\n", encoding="utf-8")
    (docs / "http.txt").write_text("HTTP status codes describe the result of a request.\n", encoding="utf-8")
    reindex()
    embed_pending(store, embedder)
    return store


def names(data):
    return [r["name"] for r in data["results"]]


def test_embedding_text_carries_file_name_and_heading():
    assert embedding_text("a.md", "概要", "本文") == "a.md / 概要\n本文"
    assert embedding_text("a.md", None, "本文") == "a.md\n本文"


def test_embed_pending_only_embeds_new_chunks(docs, store, reindex, embedder):
    (docs / "a.md").write_text("最初の文書", encoding="utf-8")
    reindex()
    assert store.vector_counts() == (0, 1)

    assert embed_pending(store, embedder).embedded == 1
    assert store.vector_counts() == (1, 0)
    assert embed_pending(store, embedder).embedded == 0

    (docs / "b.md").write_text("二つ目の文書", encoding="utf-8")
    reindex()
    assert store.vector_counts() == (1, 1)
    assert embed_pending(store, embedder).embedded == 1


def test_vectors_follow_their_chunks(docs, store, reindex, embedder):
    a, b = docs / "a.md", docs / "b.md"
    a.write_text("最初の文書", encoding="utf-8")
    b.write_text("二つ目の文書", encoding="utf-8")
    reindex()
    embed_pending(store, embedder)

    a.write_text("書き換えた文書", encoding="utf-8")
    b.unlink()
    reindex()

    assert store.vector_counts() == (0, 1)
    assert store.db.execute("SELECT COUNT(*) FROM chunks_vec").fetchone()[0] == 0


def test_changing_the_model_discards_old_vectors(indexed):
    other = FakeEmbedder("other-model")
    with pytest.raises(NoVectors, match="re-embed"):
        search_semantic(indexed, other, "猫")

    report = embed_pending(indexed, other)

    assert report.reset is True
    assert report.embedded == 3
    assert indexed.vector_model() == ("other-model", 64)
    assert names(search_semantic(indexed, other, "吾輩は猫である"))[0] == "cat.md"


def test_semantic_search_requires_vectors(docs, store, reindex, embedder):
    (docs / "a.md").write_text("文書", encoding="utf-8")
    reindex()
    with pytest.raises(NoVectors, match="qany index"):
        search_semantic(store, embedder, "文書")


def test_semantic_search_ranks_by_similarity(indexed, embedder):
    data = search_semantic(indexed, embedder, "名前はまだ無い猫")
    assert data["kind"] == "semantic"
    assert data["model"] == "fake-model"
    assert names(data)[0] == "cat.md"
    scores = [r["score"] for r in data["results"]]
    assert scores == sorted(scores, reverse=True)
    assert names(search_semantic(indexed, embedder, "status codes of a request"))[0] == "http.txt"
    assert names(search_semantic(indexed, embedder, "")) == []


def test_semantic_search_filters_by_extension(indexed, embedder):
    assert names(search_semantic(indexed, embedder, "猫", exts=["txt"])) == ["http.txt"]
    assert names(search_semantic(indexed, embedder, "猫", source="other")) == []


def test_semantic_search_fills_the_limit_when_one_file_dominates(docs, store, reindex, embedder):
    paragraphs = "\n\n".join("猫の話。" * 40 + f"第{i}段落。" for i in range(40))
    (docs / "long.md").write_text(paragraphs, encoding="utf-8")
    for i in range(3):
        (docs / f"other{i}.md").write_text(f"天気の記録 {i}。晴れのち曇り。", encoding="utf-8")
    reindex()
    embed_pending(store, embedder)
    assert store.vector_counts()[0] > 30

    data = search_semantic(store, embedder, "猫の話", limit=3)

    assert len(data["results"]) == 3
    assert names(data)[0] == "long.md"


def test_hybrid_puts_files_found_by_both_searches_first(indexed, embedder):
    data = search_hybrid(indexed, embedder, "吾輩は猫である")
    assert data["kind"] == "hybrid"
    top = data["results"][0]
    assert top["name"] == "cat.md"
    assert top["ranks"] == {"text": 1, "semantic": 1}
    assert "<<吾輩は猫である>>" in top["match"]["snippet"]
    assert all("text" not in r["ranks"] for r in data["results"][1:])
    assert len({r["path"] for r in data["results"]}) == len(data["results"])


def test_hybrid_still_answers_when_no_words_match(indexed, embedder):
    data = search_hybrid(indexed, embedder, "名前の無い猫の物語")
    assert names(data)[0] == "cat.md"
    assert data["results"][0]["ranks"] == {"semantic": 1}


def test_hybrid_ignores_files_that_match_only_some_terms(docs, store, reindex, embedder):
    (docs / "answer.md").write_text("行政が生成モデルを調達して利用するときの決まり\n", encoding="utf-8")
    for i in range(6):
        (docs / f"noise{i}.txt").write_text(f"alpha beta gamma delta {i} " * 20, encoding="utf-8")
    reindex()
    embed_pending(store, embedder)

    data = search_hybrid(store, embedder, "行政が生成モデルを調達して利用する決まり alpha")

    assert names(data)[0] == "answer.md"
    assert all("any" not in r["ranks"] for r in data["results"])


def test_hybrid_counts_a_phrase_match_twice(indexed, embedder):
    data = search_hybrid(indexed, embedder, "status codes")
    top = data["results"][0]
    assert top["name"] == "http.txt"
    assert top["ranks"] == {"phrase": 1, "text": 1, "semantic": 1}


class FakeReranker:
    """Scores a passage by how often it contains the marker word."""

    name = "fake-reranker"

    def __init__(self, marker):
        self.marker = marker
        self.calls = []

    def score(self, query, passages):
        self.calls.append((query, passages))
        return [float(p.count(self.marker)) for p in passages]


def test_deep_mode_reorders_the_top_results(indexed, embedder):
    plain = search_hybrid(indexed, embedder, "名前はまだ無い猫")
    assert names(plain)[0] == "cat.md"
    assert plain["reranker"] is None

    reranker = FakeReranker("散歩")
    data = search_hybrid(indexed, embedder, "名前はまだ無い猫", reranker=reranker, rerank_depth=2)

    assert data["reranker"] == "fake-reranker"
    query, passages = reranker.calls[0]
    assert query == "名前はまだ無い猫"
    assert len(passages) == 2
    assert passages[0].startswith("cat.md / 猫\n") and "吾輩は猫である" in passages[0]
    by_name = {r["name"]: r for r in data["results"]}
    assert by_name["dog.md"]["ranks"]["rerank"] == 1
    assert "rerank" not in data["results"][-1]["ranks"]
    assert sorted(names(data)) == sorted(names(plain))


def test_deep_mode_keeps_a_result_both_orders_agree_on(indexed, embedder):
    data = search_hybrid(indexed, embedder, "名前はまだ無い猫", reranker=FakeReranker("吾輩"), rerank_depth=10)
    assert names(data)[0] == "cat.md"
    assert data["results"][0]["ranks"]["rerank"] == 1
