"""
hybrid_search.py - the parts of hybrid search that need neither the database nor a model:
turning a question into a keyword query, and fusing ranked lists with Reciprocal Rank Fusion.

Hybrid search runs two searches over the user's chunks:
  - the vector search (meaning: finds paraphrases and other word forms),
  - a keyword search with Postgres full-text search (the question's own words: names, numbers, rare terms).
    Words are stemmed in the database (migration 0008), so other forms of the same word match too.
Their scores can't be compared (cosine similarity vs. ts_rank_cd), so the lists are fused by rank only.
"""
import re
from typing import Callable, Dict, Hashable, List, Optional, Sequence

from app.schemas.query import ChunkSource

# Chunks each search returns before fusion
HYBRID_CANDIDATES = 20
# RRF constant from Cormack et al. (2009); larger values flatten the difference between the top ranks
RRF_K = 60

# Words of one letter ("и", "в", "a") match almost every chunk; they are dropped (numbers such as "4" are kept)
MIN_WORD_LENGTH = 2
# The most common function words in Bulgarian and English. The index keeps every word,
# and a question is full of these, so they would make the keyword search favour chunks that only share them.
STOPWORDS = frozenset("""
    на от за се да не по са ли как кои кой коя кое какво какъв каква какви къде кога защо колко
    ще би бил била било били съм си сме сте е и или но че ако то те той тя ние вие аз ти тази този това
    тези там тук със във към при през след преди между без до като също още само му ѝ им ги го я ми ни ви
    the of and or to in on at by for with from as is are was were be been being it its this that these those
    what which who whom whose when where why how do does did has have had not no can could would should
    will shall may might must an about into than then there their they them he she his her we you your our
""".split())


def keyword_query(question: str) -> Optional[str]:
    """
    The question's content words, separated by spaces: the input of the SQL function stemmed_tsquery
    (migration 0008), which stems them and joins them with OR. So a chunk matches if it contains ANY of them
    (ts_rank_cd then ranks chunks with more of them higher); a natural-language question has words that no
    single chunk contains, so requiring all of them would find nothing. Operators the user may have typed
    (quotes, "-") are dropped. None when nothing searchable is left.
    """
    words: List[str] = []
    seen = set()
    for word in re.findall(r"\w+", question.lower()):
        word = word.strip("_")
        if (len(word) < MIN_WORD_LENGTH and not word.isdigit()) or word in STOPWORDS or word in seen:
            continue
        seen.add(word)
        words.append(word)
    return " ".join(words) if words else None


def chunk_key(source: ChunkSource) -> Hashable:
    """What makes two results the same chunk: its id when the search returned one."""
    if source.chunk_id is not None:
        return source.chunk_id
    return (source.file_name, source.chunk_index, source.content)


def rrf_fuse(
    ranked_lists: Sequence[Sequence[ChunkSource]],
    k: int = RRF_K,
    key: Callable[[ChunkSource], Hashable] = chunk_key,
) -> List[ChunkSource]:
    """
    Reciprocal Rank Fusion: each chunk scores the sum of 1 / (k + rank) over the lists it is in (rank from 1),
    best first. A chunk found by both searches beats one that only one of them ranked a little higher.
    Ties keep the order in which the chunks were first seen, so the first list wins ties.
    Each chunk is the first copy seen, with its score in metadata["rrf_score"].
    """
    scores: Dict[Hashable, float] = {}
    first: Dict[Hashable, ChunkSource] = {}
    for ranked in ranked_lists:
        for rank, source in enumerate(ranked, start=1):
            chunk = key(source)
            if chunk not in first:
                first[chunk] = source
                scores[chunk] = 0.0
            scores[chunk] += 1.0 / (k + rank)

    order = sorted(first, key=lambda chunk: scores[chunk], reverse=True)  # stable: ties keep first-seen order
    fused = []
    for chunk in order:
        source = first[chunk]
        source.metadata = {**source.metadata, "rrf_score": round(scores[chunk], 6)}
        fused.append(source)
    return fused
