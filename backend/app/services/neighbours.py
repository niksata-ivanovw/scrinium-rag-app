"""
neighbours.py - adds the chunks just before and after the best search results.

A fact is often split from what makes it findable: the sentence that names the person is in one chunk, and the
date is in the next. The search finds the first chunk, and the answer needs the second. So the chunks on both
sides of the strongest results are added, in document order, right after the result they belong to.
"""
from typing import Callable, Iterable, List, Sequence, Tuple

from llama_index.core.schema import NodeWithScore, TextNode

from app.services.query_decomposition import chunk_key

# How many of the best results get their neighbours. With 2 results x 2 sides the LLM gets up to 4 more chunks.
NEIGHBOURS_OF = 2
# Metadata key on an added chunk: the chunk_index of the result it was added for
NEIGHBOUR_KEY = "neighbour_of"

# (document_id, chunk_index) pairs -> those chunks, as nodes
Lookup = Callable[[Sequence[Tuple[int, int]]], List[NodeWithScore]]


def _position(node: NodeWithScore):
    meta = node.node.metadata
    doc, index = meta.get("document_id"), meta.get("chunk_index")
    return (doc, index) if isinstance(doc, int) and isinstance(index, int) else None


def add_neighbours(nodes: Sequence[NodeWithScore], lookup: Lookup, of: int = NEIGHBOURS_OF) -> List[NodeWithScore]:
    """
    `nodes` with the chunks before and after each of the first `of` (the best) inserted around it: previous chunk,
    result, next chunk. Chunks that are already in the list are not added again. If the lookup fails, `nodes`
    is returned as it is.
    """
    wanted = {}
    for node in nodes[:of]:
        position = _position(node)
        if position:
            doc, index = position
            wanted[node.node.node_id] = [(doc, index - 1), (doc, index + 1)]
    if not wanted:
        return list(nodes)
    try:
        found = {_position(n): n for n in lookup([p for pair in wanted.values() for p in pair if p[1] >= 0])}
    except Exception:
        return list(nodes)

    seen = {chunk_key(n) for n in nodes}
    result: List[NodeWithScore] = []
    for node in nodes:
        before, after = [], []
        for side, (doc, index) in zip((before, after), wanted.get(node.node.node_id, [])):
            neighbour = found.get((doc, index))
            if neighbour is not None and chunk_key(neighbour) not in seen:
                seen.add(chunk_key(neighbour))
                neighbour.node.metadata = {**neighbour.node.metadata, NEIGHBOUR_KEY: node.node.metadata["chunk_index"]}
                neighbour.node.excluded_llm_metadata_keys = [*neighbour.node.excluded_llm_metadata_keys, NEIGHBOUR_KEY]
                side.append(neighbour)
        result.extend([*before, node, *after])
    return result


def is_neighbour(node: NodeWithScore) -> bool:
    return NEIGHBOUR_KEY in node.node.metadata
