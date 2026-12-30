"""Unit tests for hybrid search: the keyword query and Reciprocal Rank Fusion. No database or model needed."""
import pytest

from app.schemas.query import ChunkSource
from app.services.hybrid_search import RRF_K, chunk_key, keyword_query, rrf_fuse


def chunk(chunk_id, text=None, score=0.5, **meta):
    return ChunkSource(content=text or f"chunk {chunk_id}", similarity_score=score, metadata=meta, chunk_id=chunk_id)


def ids(sources):
    return [s.chunk_id for s in sources]


# --- keyword_query ---------------------------------------------------------------------------------------

def test_keyword_query_keeps_content_words():
    assert keyword_query("Who painted the Mona Lisa?") == "painted mona lisa"


def test_keyword_query_bulgarian_drops_stopwords_and_keeps_numbers():
    assert keyword_query("Колко точки получава човекът на позиция 4?") == "точки получава човекът позиция 4"


def test_keyword_query_lowercases_and_removes_duplicates():
    assert keyword_query("Ботев, БОТЕВ и ботев") == "ботев"


def test_keyword_query_drops_operators_the_user_typed():
    # only the words themselves go to stemmed_tsquery
    assert keyword_query('"Red Bull" -race or rules') == "red bull race rules"


def test_keyword_query_drops_single_letters_but_not_digits():
    assert keyword_query("a b в 7 x") == "7"


@pytest.mark.parametrize("question", ["", "   ", "?!", "what is it?", "и в на"])
def test_keyword_query_none_without_content_words(question):
    assert keyword_query(question) is None


# --- rrf_fuse --------------------------------------------------------------------------------------------

def test_rrf_scores_are_sum_of_reciprocal_ranks():
    fused = rrf_fuse([[chunk(1), chunk(2)], [chunk(2), chunk(3)]])
    scores = {s.chunk_id: s.metadata["rrf_score"] for s in fused}
    assert scores[1] == pytest.approx(1 / (RRF_K + 1), abs=1e-6)
    assert scores[2] == pytest.approx(1 / (RRF_K + 2) + 1 / (RRF_K + 1), abs=1e-6)
    assert scores[3] == pytest.approx(1 / (RRF_K + 2), abs=1e-6)


def test_rrf_chunk_found_by_both_searches_wins():
    vector = [chunk(1), chunk(2), chunk(3)]
    keyword = [chunk(4), chunk(3), chunk(5)]
    assert ids(rrf_fuse([vector, keyword])) == [3, 1, 4, 2, 5]


def test_rrf_ties_keep_first_list_order():
    # 1 and 2 are both rank 1 in one list: equal scores, the first list's chunk comes first
    assert ids(rrf_fuse([[chunk(1)], [chunk(2)]])) == [1, 2]


def test_rrf_returns_each_chunk_once_and_keeps_the_first_copy():
    vector_copy = chunk(7, score=0.81)
    keyword_copy = chunk(7, score=0.81, keyword_score=0.3)
    fused = rrf_fuse([[vector_copy], [keyword_copy]])
    assert len(fused) == 1
    assert fused[0] is vector_copy
    assert "rrf_score" in fused[0].metadata


def test_rrf_with_one_empty_list_keeps_the_other_order():
    assert ids(rrf_fuse([[chunk(3), chunk(1), chunk(2)], []])) == [3, 1, 2]
    assert rrf_fuse([[], []]) == []


def test_rrf_small_k_rewards_top_ranks_more():
    # chunk 1: rank 1 in one list; chunk 2: rank 3 in both. With k=60 agreement wins, with k=0 the top rank does.
    lists = lambda: [[chunk(1), chunk(4), chunk(2)], [chunk(3), chunk(5), chunk(2)]]  # noqa: E731
    assert ids(rrf_fuse(lists(), k=60))[0] == 2
    assert ids(rrf_fuse(lists(), k=0))[0] == 1


def test_chunk_key_without_id_uses_file_index_and_content():
    a = ChunkSource(content="same", similarity_score=0.1, file_name="a.docx", chunk_index=0)
    b = ChunkSource(content="same", similarity_score=0.9, file_name="a.docx", chunk_index=0)
    c = ChunkSource(content="same", similarity_score=0.9, file_name="b.docx", chunk_index=0)
    assert chunk_key(a) == chunk_key(b) != chunk_key(c)
    assert len(rrf_fuse([[a], [b, c]])) == 2


def test_chunk_id_is_not_sent_to_clients():
    assert "chunk_id" not in chunk(1).model_dump()
