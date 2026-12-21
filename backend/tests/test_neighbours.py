"""Adding the chunks around the best results, and numbering the excerpts. No database or model needed."""
from llama_index.core.llms import MockLLM
from llama_index.core.schema import MetadataMode, NodeWithScore, TextNode

from app.services.chat_service import build_chat_engine, context_text, number_excerpts
from app.services.neighbours import NEIGHBOUR_KEY, add_neighbours
from tests.test_follow_up_search import FakeRetriever


def chunk(doc, index, text=None):
    return NodeWithScore(node=TextNode(
        text=text or f"d{doc}c{index}", metadata={"file_name": f"f{doc}", "document_id": doc, "chunk_index": index}
    ), score=0.5)


def texts(nodes):
    return [n.node.get_content() for n in nodes]


def lookup_from(store):
    calls = []

    def lookup(positions):
        calls.append(list(positions))
        return [chunk(doc, index) for doc, index in positions if (doc, index) in store]
    return lookup, calls


def test_neighbours_go_around_the_best_results_in_document_order():
    lookup, calls = lookup_from({(1, 4), (1, 6), (2, 0), (2, 2), (3, 8)})
    nodes = add_neighbours([chunk(1, 5), chunk(2, 1), chunk(3, 9)], lookup)
    assert texts(nodes) == ["d1c4", "d1c5", "d1c6", "d2c0", "d2c1", "d2c2", "d3c9"]  # only the best 2 get neighbours
    assert nodes[0].node.metadata[NEIGHBOUR_KEY] == 5 and NEIGHBOUR_KEY not in nodes[1].node.metadata
    assert NEIGHBOUR_KEY not in nodes[0].node.get_content(MetadataMode.LLM)
    assert len(calls) == 1  # one query for all of them


def test_chunks_already_found_are_not_added_twice():
    lookup, _ = lookup_from({(1, 4), (1, 5), (1, 6)})
    nodes = add_neighbours([chunk(1, 5), chunk(1, 6)], lookup)
    assert texts(nodes) == ["d1c4", "d1c5", "d1c6"]


def test_no_chunk_before_the_first_and_a_failed_lookup_changes_nothing():
    lookup, calls = lookup_from({(1, 1)})
    assert texts(add_neighbours([chunk(1, 0)], lookup)) == ["d1c0", "d1c1"]
    assert calls == [[(1, 1)]]

    def broken(positions):
        raise RuntimeError("database down")
    assert texts(add_neighbours([chunk(1, 0)], broken)) == ["d1c0"]


def test_chunks_without_a_position_are_left_alone():
    node = NodeWithScore(node=TextNode(text="x", metadata={"file_name": "f"}), score=0.1)
    assert add_neighbours([node], lambda positions: 1 / 0) == [node]


def test_excerpts_are_numbered_in_order():
    nodes = [chunk(1, 0), chunk(2, 0)]
    number_excerpts(nodes)
    assert context_text(nodes).startswith("[1]\nfile_name: f1")
    assert "\n\n[2]\nfile_name: f2" in context_text(nodes)
    assert texts(nodes) == ["d1c0", "d2c0"]  # what the app shows is unchanged


class NeighbourRetriever(FakeRetriever):
    def chunks_at(self, positions):
        return [chunk(doc, index) for doc, index in positions]


def test_engine_adds_neighbours_and_cites_only_when_asked():
    retriever = NeighbourRetriever(lambda query: [chunk(1, 3)])
    plain = build_chat_engine(retriever, MockLLM(), []).chat("въпрос")
    assert texts(plain.source_nodes) == ["d1c3"] and "[1]" not in plain.response

    retriever = NeighbourRetriever(lambda query: [chunk(1, 3)])
    response = build_chat_engine(retriever, MockLLM(), [], neighbours=True, cite_sources=True).chat("въпрос")
    assert texts(response.source_nodes) == ["d1c2", "d1c3", "d1c4"]
    # MockLLM answers with its prompt: the numbered excerpts and the instruction to cite them
    assert "[1]\nfile_name: f1" in response.response and "[3]\n" in response.response
    assert "square brackets" in response.response
