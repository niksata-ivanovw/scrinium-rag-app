"""
follow_up_search.py - the second search round, for questions whose second lookup depends on the first answer.

"Where was the author of X born?" needs two searches: the first finds who wrote X, and only then can the second
look for that person's birthplace. After the first round the LLM reads what was found and, if a fact is missing,
writes one search query for it, using the names it just read. There is never more than one extra round.
"""
import json
import logging
import os
from typing import Hashable, List, Mapping, Optional, Sequence

from llama_index.core.llms import LLM, ChatMessage, MessageRole
from llama_index.core.schema import NodeWithScore

logger = logging.getLogger("rag.follow_up")

# The most chunks the second round adds, and the most there are after it
MAX_FOLLOW_UP_CHUNKS = 4
MAX_CHUNKS = 12
# Metadata key on a chunk that only the second round found: the query that found it
FOLLOW_UP_KEY = "follow_up_query"
# The reranker's score (0-1) from which a chunk is taken to answer the question, so nothing has to be checked.
# Measured with the eval questions: see "Second search" in the README.
CLEAR_MATCH = 0.98
# Longest reply, in tokens: see MAX_REPLY_TOKENS in query_decomposition.py
MAX_REPLY_TOKENS = 200

FOLLOW_UP_PROMPT = """Question: {question}

Do not answer the question. Check whether the excerpts above state every fact needed to answer it.

- If they do, return empty strings.
- If a fact is missing, name it in "missing" and write one search question for it in "query". If the question describes
  someone or something ("the author of X", "the city where Y"), and the excerpts say who or what that is, use the name
  in the query. Take names only from the question and the excerpts, never from your own knowledge.
- The query must make sense on its own, ask only for the missing fact, and be in the language of the question.

Examples:
Question "Колко жители има градът, в който е роден Пенчо Семов?", and the excerpts say he was born in Габрово but not how many people live there:
{{"missing": "броят на жителите на Габрово", "query": "Колко жители има Габрово?"}}
Question "Кога е роден Пенчо Семов?", and the excerpts give the date:
{{"missing": "", "query": ""}}
"""

_SCHEMA = {
    "type": "object",
    "properties": {"missing": {"type": "string"}, "query": {"type": "string"}},
    "required": ["missing", "query"],
}


def enabled_from_env(env: Mapping[str, str] = os.environ) -> bool:
    """FOLLOW_UP_SEARCH=0 turns the second search off."""
    return env.get("FOLLOW_UP_SEARCH", "1").strip().lower() not in ("0", "false", "no")


def node_key(node: NodeWithScore) -> Hashable:
    """What makes two results the same chunk. Nodes don't carry the chunk id that hybrid_search.chunk_key uses."""
    meta = node.node.metadata
    return meta.get("document_id"), meta.get("file_name"), meta.get("chunk_index"), node.node.text


def has_clear_match(nodes: Sequence[NodeWithScore]) -> bool:
    """
    True if the reranker is sure that one of the chunks answers the question. The check for a missing fact costs
    seconds, and for a question whose answer isn't in one place the reranker scores every chunk lower.
    Without a reranker there is no such score, so it is always False.
    """
    return any(node.node.metadata.get("rerank_score", 0.0) >= CLEAR_MATCH for node in nodes)


def follow_up_query(question: str, context: str, searched: Sequence[str], llm: LLM) -> Optional[str]:
    """
    The query for the second round, or None if nothing is missing. `context` is the text of the excerpts as the
    answer prompt shows it: with the same beginning, Ollama can reuse its work on it for the answer.
    `searched` are the queries of the first round; repeating one would find the same chunks.
    If the model fails, the question is answered from the first round.
    """
    try:
        options = {**getattr(llm, "additional_kwargs", {}), "num_predict": MAX_REPLY_TOKENS}
        reply = llm.model_copy(update={"temperature": 0.0, "additional_kwargs": options}).chat(
            [
                ChatMessage(role=MessageRole.SYSTEM, content=context),
                ChatMessage(role=MessageRole.USER, content=FOLLOW_UP_PROMPT.format(question=question)),
            ],
            format=_SCHEMA,
        ).message.content
        data = json.loads(reply)
        missing, query = data["missing"].strip(), data["query"].strip()
    except Exception as e:
        logger.warning("Could not check what is missing, answering from the first search: %s", e)
        return None
    if not missing or not query or query.casefold() in {s.strip().casefold() for s in searched}:
        return None
    logger.info("Second search for %r: %s", missing, query)
    return query


def add_follow_up(
    first: Sequence[NodeWithScore], second: Sequence[NodeWithScore], query: str, limit: int = MAX_CHUNKS
) -> List[NodeWithScore]:
    """
    The first round's chunks, then up to MAX_FOLLOW_UP_CHUNKS new ones from the second, `limit` in total.
    If there are too many, the first round loses its last (weakest) chunks: the second round was made
    for a fact that the first one didn't have.
    """
    known = {node_key(node) for node in first}
    new = [node for node in second if node_key(node) not in known][:MAX_FOLLOW_UP_CHUNKS]
    for node in new:
        node.node.metadata = {**node.node.metadata, FOLLOW_UP_KEY: query}
        node.node.excluded_llm_metadata_keys = [*node.node.excluded_llm_metadata_keys, FOLLOW_UP_KEY]
    return [*first[: limit - len(new)], *new]
