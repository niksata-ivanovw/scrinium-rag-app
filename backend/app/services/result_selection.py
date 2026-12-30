"""
result_selection.py - picks which of the reranked chunks go to the LLM.

By score alone, one document that matches well can take every place, and a question about several documents ("which
of my documents mention X?", "compare X and Y") loses the others. So the best chunk of every document that scores
high enough gets a place first, and the rest are filled by score. Like MMR this trades some score for variety, but
it only looks at which document a chunk is from.
"""
import os
import re
from typing import Hashable, List, Mapping, Optional, Sequence

from app.schemas.query import ChunkSource
from app.services.hybrid_search import chunk_key

# Lowest reranker score (0-1) with which a document's best chunk gets a place.
# Lower values swapped in chunks that don't answer the question (evaluation/tune_doc_quota.py, results in the README).
DEFAULT_QUOTA_MIN_SCORE = 0.1
# Metadata key on a chunk of a split question: the question or sub-question it scored best for
FOUND_FOR_KEY = "found_for"

# The most chunks a question that asks for a list gets, unless the user's own setting is higher
MAX_LIST_TOP_K = 10
# "Кои" is always plural; "кой" isn't. In English the noun after "which" tells ("which authors"), also with an
# adjective for the usual ones ("which Bulgarian authors", but not "which author writes").
_ASKS_FOR_LIST = re.compile(
    r"\b(кои|изброй(те)?|всички|колко от)\b"
    r"|\bwhich\s+(of|are|(?!(?:is|was|does|has|this)\b)\w+(?<!s)s)\b"
    r"|\bwhich\s+\w+\s+(authors|writers|poets|people|documents|files|books|works|countries|cities|companies|years)\b"
    r"|\b(what|who) are\b|\b(list|name|give me) (all|every)\b|\blist the\b|\bhow many of\b",
    re.IGNORECASE,
)


def places_for(question: str, top_k: int) -> int:
    """
    How many chunks the LLM gets for this question. The answer to "which authors ...?" is spread over many
    documents, one chunk each, so `top_k` places are too few: a question that asks for a list gets twice as many.
    """
    if not _ASKS_FOR_LIST.search(question):
        return top_k
    return max(top_k, min(2 * top_k, MAX_LIST_TOP_K))


def quota_from_env(env: Mapping[str, str] = os.environ) -> Optional[float]:
    """DOC_QUOTA_MIN_SCORE as a number, None when it is 0 or less (no quota). Raises ValueError on a typo."""
    text = env.get("DOC_QUOTA_MIN_SCORE", "").strip()
    try:
        value = float(text) if text else DEFAULT_QUOTA_MIN_SCORE
    except ValueError:
        raise ValueError(f"DOC_QUOTA_MIN_SCORE must be a number, not {text!r}") from None
    return value if value > 0 else None


def score_of(source: ChunkSource) -> float:
    return source.metadata.get("rerank_score", 0.0)


def document_of(source: ChunkSource) -> Hashable:
    return source.metadata.get("document_id") or source.file_name


def merge_ranked(queries: Sequence[str], results: Sequence[Sequence[ChunkSource]]) -> List[ChunkSource]:
    """
    One list, best first, from the reranked results of several queries. A chunk found by more than one keeps its
    best score: a chunk that fully answers one half of a question scores low for the whole question.
    """
    best: dict = {}
    for query, sources in zip(queries, results):
        for source in sources:
            key = chunk_key(source)
            if key not in best or score_of(source) > score_of(best[key]):
                source.metadata = {**source.metadata, FOUND_FOR_KEY: query}
                best[key] = source
    return sorted(best.values(), key=score_of, reverse=True)


def select(
    ranked: Sequence[ChunkSource],
    top_k: int,
    min_score: Optional[float],
    first: Sequence[ChunkSource] = (),
) -> List[ChunkSource]:
    """
    `top_k` of the `ranked` chunks (best first), in the order of their scores. Places are given to
      1. the chunks in `first` (the best one for each sub-question),
      2. the best chunk of each document that isn't in yet, if it scores at least `min_score` (None: skip this step),
      3. the best of the rest.
    """
    chosen: dict = {}

    def add(source: ChunkSource) -> None:
        if len(chosen) < top_k:
            chosen.setdefault(chunk_key(source), source)

    for source in first:
        add(source)
    if min_score is not None:
        documents = {document_of(s) for s in chosen.values()}
        for source in ranked:
            if document_of(source) not in documents and score_of(source) >= min_score:
                documents.add(document_of(source))
                add(source)
    for source in ranked:
        add(source)
    return [s for s in ranked if chunk_key(s) in chosen]


def select_for_parts(
    question: str,
    parts: Sequence[str],
    results: Sequence[Sequence[ChunkSource]],
    top_k: int,
    min_score: Optional[float],
) -> List[ChunkSource]:
    """
    The chunks for a question split into `parts`. `results` are the reranked chunks for the whole question, then for
    each part. The best chunk of every part gets a place unless it scores below the quota's threshold: nothing was
    found for that part then. With more parts than `top_k`, there is one chunk per part.
    """
    floor = DEFAULT_QUOTA_MIN_SCORE if min_score is None else min_score
    best_per_part = [found[0] for found in results[1:] if found and score_of(found[0]) >= floor]
    # Before merging, because a chunk that two queries found is one object per query and only the better one is kept
    wanted = {chunk_key(s) for s in best_per_part}
    ranked = merge_ranked([question, *parts], results)
    first = [s for s in ranked if chunk_key(s) in wanted]
    return select(ranked, max(top_k, len(parts)), min_score, first)
