"""HybridRetriever and the keyword search query, with a fake database and fake models."""
import sys
import types

import pytest

from app.schemas.query import ChunkSource
from app.services import retriever as retriever_module
from app.services.retriever import KEYWORD_SQL, VectorRetrieverService

try:
    import torch  # noqa: F401  (the real reranker module needs it)
except ImportError:
    # Without torch, chat_service can still be tested: it only needs these two names from the reranker module
    stub = types.ModuleType("app.services.reranker")
    stub.RERANK_CANDIDATES = 8
    stub.Reranker = object
    sys.modules.setdefault("app.services.reranker", stub)

from llama_index.core.schema import QueryBundle  # noqa: E402

from app.services.chat_service import HybridRetriever, rerank_candidates  # noqa: E402


def chunk(chunk_id, score=0.5):
    return ChunkSource(content=f"chunk {chunk_id}", similarity_score=score, chunk_id=chunk_id)


# --- the keyword search query ----------------------------------------------------------------------------

class FakeCursor:
    def __init__(self, rows):
        self.rows, self.executed = rows, []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params):
        self.executed.append((sql, params))

    def fetchall(self):
        return self.rows


class FakePool:
    def __init__(self, rows=()):
        self.cursor = FakeCursor(list(rows))
        self.released = 0

    def get_connection(self):
        pool = self

        class Conn:
            def cursor(self):
                return pool.cursor
        return Conn()

    def release_connection(self, conn):
        self.released += 1


class FakeEmbed:
    def __init__(self):
        self.calls = 0

    def get_query_embedding(self, text):
        self.calls += 1
        return [0.1, 0.2]


@pytest.fixture(autouse=True)
def no_pgvector(monkeypatch):
    monkeypatch.setattr(retriever_module, "register_vector", lambda conn: None)


def test_keyword_search_sends_content_words_with_user_and_document_filter():
    pool = FakePool(rows=[(42, " text ", 0.7, {"file_name": "a.docx", "chunk_index": 3}, 0.25)])
    service = VectorRetrieverService(pool, FakeEmbed())
    hits = service.keyword_search("Кой е Христо Ботев?", user_id=5, top_k=20, document_ids=[3, 4])

    sql, params = pool.cursor.executed[0]
    assert sql is KEYWORD_SQL
    assert params["query"] == "христо ботев"
    assert params["user_id"] == 5 and params["ids"] == [3, 4] and params["top_k"] == 20
    assert pool.released == 1

    [hit] = hits
    assert hit.chunk_id == 42 and hit.content == "text" and hit.similarity_score == 0.7
    assert hit.file_name == "a.docx" and hit.chunk_index == 3
    assert hit.metadata["keyword_score"] == 0.25


def test_keyword_sql_uses_the_stemmed_query_and_ts_rank_cd():
    assert "stemmed_tsquery(" in KEYWORD_SQL
    assert "ts_rank_cd(" in KEYWORD_SQL
    assert "content_tsv @@" in KEYWORD_SQL
    assert "d.user_id = %(user_id)s" in KEYWORD_SQL


def test_keyword_search_skips_the_database_without_content_words():
    pool, embed = FakePool(), FakeEmbed()
    assert VectorRetrieverService(pool, embed).keyword_search("и?", user_id=1) == []
    assert pool.cursor.executed == [] and embed.calls == 0


def test_hybrid_search_embeds_the_question_once():
    pool, embed = FakePool(), FakeEmbed()
    VectorRetrieverService(pool, embed).hybrid_search("Mona Lisa painter", user_id=1, top_k=20)
    assert embed.calls == 1
    assert len(pool.cursor.executed) == 2  # vector search, then keyword search


# --- HybridRetriever -------------------------------------------------------------------------------------

class FakeService:
    def __init__(self, vector_hits, keyword_hits):
        self.vector_hits, self.keyword_hits, self.calls = vector_hits, keyword_hits, []

    def hybrid_search(self, question, user_id, top_k, document_ids):
        self.calls.append(dict(question=question, user_id=user_id, top_k=top_k, document_ids=document_ids))
        return list(self.vector_hits), list(self.keyword_hits)


class FakeReranker:
    """Reverses the order it is given, so the test can tell it ran."""

    def __init__(self):
        self.seen = None

    def rerank(self, question, sources, top_n):
        self.seen = [s.chunk_id for s in sources]
        return list(reversed(sources))[:top_n]


def retrieve(retriever, question="q"):
    return [n.node.text for n in retriever.retrieve(QueryBundle(question))]


def test_hybrid_retriever_fuses_and_keeps_top_k_without_reranker():
    service = FakeService([chunk(1), chunk(2), chunk(3)], [chunk(4), chunk(3), chunk(5)])
    retriever = HybridRetriever(service, user_id=9, top_k=2, document_ids=[1])
    assert retrieve(retriever, "question") == ["chunk 3", "chunk 1"]
    assert service.calls == [dict(question="question", user_id=9, top_k=20, document_ids=[1])]


def test_hybrid_retriever_reranks_the_best_candidates():
    vector = [chunk(i) for i in range(1, 11)]
    keyword = [chunk(i) for i in range(11, 21)]
    reranker = FakeReranker()
    retriever = HybridRetriever(FakeService(vector, keyword), user_id=1, top_k=2, reranker=reranker, candidates=4)
    texts = retrieve(retriever)
    # RRF interleaves the two lists: 1, 11, 2, 12, ...; the reranker gets the best 4 and keeps 2
    assert reranker.seen == [1, 11, 2, 12]
    assert texts == ["chunk 12", "chunk 2"]


def test_hybrid_retriever_scores_and_llm_metadata():
    retriever = HybridRetriever(FakeService([chunk(1, score=0.83)], [chunk(1, score=0.83)]), user_id=1, top_k=1)
    [node] = retriever.retrieve(QueryBundle("q"))
    assert node.score == 0.83  # cosine similarity, as with plain vector search
    assert "rrf_score" in node.node.metadata
    assert "rrf_score" in node.node.excluded_llm_metadata_keys


def test_hybrid_retriever_fetches_at_least_candidates_per_search():
    service = FakeService([], [])
    HybridRetriever(service, user_id=1, top_k=10, reranker=FakeReranker(), candidates=30).retrieve(QueryBundle("q"))
    assert service.calls[0]["top_k"] == 30


@pytest.mark.parametrize("top_k, expected", [(1, 8), (4, 8), (5, 10), (10, 20)])
def test_reranker_gets_8_or_twice_top_k(top_k, expected):
    assert rerank_candidates(top_k) == expected


def test_reranker_still_has_chunks_to_drop_at_top_k_10():
    vector = [chunk(i) for i in range(1, 21)]
    keyword = [chunk(i) for i in range(21, 41)]
    reranker = FakeReranker()
    retriever = HybridRetriever(FakeService(vector, keyword), user_id=1, top_k=10, reranker=reranker)
    assert len(retrieve(retriever)) == 10
    assert len(reranker.seen) == 20
