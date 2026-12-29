"""Choosing chunks after reranking: the per-document quota and questions split into parts. No database or model needed."""
import sys
import types

import pytest

try:
    import torch  # noqa: F401  (the real reranker module needs it)
except ImportError:
    stub = types.ModuleType("app.services.reranker")
    stub.RERANK_CANDIDATES = 8
    stub.Reranker = object
    sys.modules.setdefault("app.services.reranker", stub)

from llama_index.core.schema import MetadataMode, QueryBundle  # noqa: E402

from app.schemas.query import ChunkSource  # noqa: E402
from app.services.chat_service import HybridRetriever, PgVectorRetriever  # noqa: E402
from app.services.result_selection import (  # noqa: E402
    DEFAULT_QUOTA_MIN_SCORE, merge_ranked, quota_from_env, select, select_for_parts,
)


def chunk(name, score):
    """chunk("a1", 0.9) is a chunk of document "a"."""
    return ChunkSource(content=name, similarity_score=0.8, file_name=f"{name[0]}.docx", chunk_id=hash(name),
                       metadata={"rerank_score": score, "document_id": ord(name[0])})


def ranked(**scores):
    return sorted((chunk(n, s) for n, s in scores.items()), key=lambda c: -c.metadata["rerank_score"])


def names(sources):
    return [s.content for s in sources]


# --- the quota -------------------------------------------------------------------------------------------

ONE_STRONG_DOCUMENT = dict(a1=0.99, a2=0.98, a3=0.97, a4=0.96, b1=0.6, c1=0.3, d1=0.01)


def test_every_document_above_the_threshold_gets_its_best_chunk():
    assert names(select(ranked(**ONE_STRONG_DOCUMENT), 4, 0.2)) == ["a1", "a2", "b1", "c1"]


def test_without_a_quota_the_best_scores_win():
    assert names(select(ranked(**ONE_STRONG_DOCUMENT), 4, None)) == ["a1", "a2", "a3", "a4"]


def test_documents_below_the_threshold_change_nothing():
    assert names(select(ranked(**ONE_STRONG_DOCUMENT), 4, 0.7)) == ["a1", "a2", "a3", "a4"]


def test_weak_chunks_still_fill_empty_places():
    assert names(select(ranked(a1=0.9, b1=0.001), 4, 0.2)) == ["a1", "b1"]


def test_more_documents_than_places_keeps_the_best_ones():
    assert names(select(ranked(a1=0.9, b1=0.8, c1=0.7, d1=0.6), 2, 0.1)) == ["a1", "b1"]


def test_select_from_nothing():
    assert select([], 4, 0.1) == []


@pytest.mark.parametrize("text, value", [("", DEFAULT_QUOTA_MIN_SCORE), ("0.3", 0.3), ("0", None)])
def test_quota_from_env(text, value):
    assert quota_from_env({"DOC_QUOTA_MIN_SCORE": text}) == value


def test_a_typo_in_the_threshold_is_an_error():
    with pytest.raises(ValueError, match="DOC_QUOTA_MIN_SCORE"):
        quota_from_env({"DOC_QUOTA_MIN_SCORE": "0,1"})


# --- questions split into parts --------------------------------------------------------------------------

def test_merged_chunk_keeps_its_best_score_and_the_query_it_is_from():
    merged = merge_ranked(["whole", "part"], [ranked(a1=0.2, b1=0.5), ranked(a1=0.9)])
    assert [(s.content, s.metadata["rerank_score"], s.metadata["found_for"]) for s in merged] == [
        ("a1", 0.9, "part"), ("b1", 0.5, "whole")]


def test_a_weaker_part_keeps_its_best_chunk():
    # Same document, so only the guarantee for each part can save a5
    results = [ranked(a1=0.9, a2=0.8), ranked(a1=0.99, a2=0.98, a3=0.97, a4=0.96), ranked(a5=0.4, a6=0.3)]
    assert names(select_for_parts("w", ["p1", "p2"], results, 4, 0.1)) == ["a1", "a2", "a3", "a5"]


def test_a_part_nothing_was_found_for_takes_no_place():
    results = [ranked(a1=0.9), ranked(a1=0.99, a2=0.98, a3=0.97, a4=0.96), ranked(z1=0.001)]
    assert names(select_for_parts("w", ["p1", "p2"], results, 4, 0.1)) == ["a1", "a2", "a3", "a4"]


def test_more_parts_than_top_k_gives_one_chunk_each():
    results = [[], ranked(a1=0.9, a2=0.8), ranked(b1=0.7), ranked(c1=0.6)]
    assert names(select_for_parts("w", ["p1", "p2", "p3"], results, 1, 0.1)) == ["a1", "b1", "c1"]


# --- in the retrievers -----------------------------------------------------------------------------------

class FakeService:
    def __init__(self, found):
        self.found, self.limits = found, []

    def search(self, question, user_id, top_k, document_ids):
        self.limits.append(top_k)
        return [chunk(n, 0) for n in self.found[question]][:top_k]

    def hybrid_search(self, question, user_id, top_k, document_ids):
        hits = self.search(question, user_id, top_k, document_ids)
        return hits, []


class FakeReranker:
    """Scores a chunk by table[(question, chunk)]; the search order must not matter."""

    def __init__(self, table):
        self.table = table

    def rerank(self, question, sources, top_n):
        for s in sources:
            s.metadata = {**s.metadata, "rerank_score": self.table.get((question, s.content), 0.0)}
        return sorted(sources, key=lambda s: -s.metadata["rerank_score"])[:top_n]


@pytest.mark.parametrize("retriever_class", [PgVectorRetriever, HybridRetriever])
def test_retriever_applies_the_quota_only_when_it_is_on(retriever_class):
    service = FakeService({"q": ["b1", "a3", "a2", "a1"]})
    reranker = FakeReranker({("q", "a1"): 0.9, ("q", "a2"): 0.8, ("q", "a3"): 0.7, ("q", "b1"): 0.5})

    def texts(quota):
        retriever = retriever_class(service, user_id=1, top_k=3, reranker=reranker, quota_min_score=quota)
        return [n.node.text for n in retriever.retrieve(QueryBundle("q"))]

    assert texts(0.1) == ["a1", "a2", "b1"]
    assert texts(None) == ["a1", "a2", "a3"]


def test_retriever_searches_the_question_and_every_part():
    service = FakeService({"w": ["a1", "b1"], "pa": ["a1", "a2"], "pb": ["b2", "b1"]})
    reranker = FakeReranker({("w", "a1"): 0.1, ("pa", "a1"): 0.9, ("pa", "a2"): 0.2, ("pb", "b2"): 0.8})
    nodes = PgVectorRetriever(service, user_id=1, top_k=2, reranker=reranker, quota_min_score=0.1).retrieve_parts(
        "w", ["pa", "pb"])
    assert [n.node.text for n in nodes] == ["a1", "b2"]
    assert len(service.limits) == 3
    assert "found_for" in nodes[0].node.metadata
    assert "pa" not in nodes[0].node.get_content(MetadataMode.LLM).split("\n\n")[0]


def test_retriever_without_a_reranker_takes_turns_between_the_parts():
    service = FakeService({"w": ["a1", "a2"], "pa": ["a1", "a2"], "pb": ["b1", "b2"]})
    nodes = PgVectorRetriever(service, user_id=1, top_k=3, quota_min_score=0.1).retrieve_parts("w", ["pa", "pb"])
    assert "b1" in [n.node.text for n in nodes] and len(nodes) == 3
