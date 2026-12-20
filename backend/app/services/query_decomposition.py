"""
query_decomposition.py - splits a question that asks for several things into sub-questions.

One search for "When was X founded and who designed Y?" returns chunks that match the mix of both, so one half
often gets none. Each sub-question is also searched (and reranked) on its own, and the results are merged so that
every part keeps its best chunks.
"""
import json
import logging
import re
from typing import List, Sequence

from llama_index.core.llms import LLM
from llama_index.core.schema import NodeWithScore

logger = logging.getLogger("rag.decompose")

MAX_SUB_QUESTIONS = 4
# The most chunks the LLM gets for a split question: the same as the highest "passages per question" setting
MAX_MERGED_CHUNKS = 10
# Metadata key on a chunk: the sub-questions whose search found it
SUB_QUESTIONS_KEY = "sub_questions"
# Longest reply, in tokens. With a JSON schema the model can get stuck writing blanks (seen on a question with
# mismatched quotes), which would otherwise hold up the answer until the request times out.
MAX_REPLY_TOKENS = 300

# Only questions with one of these are given to the LLM: a conjunction, a comparison, or more than one question mark.
# The rest ask for one thing, so they skip the extra LLM call.
_MAY_HAVE_PARTS = re.compile(
    r"\b(и|или|and|or|vs|versus|двете|двамата|both|разлика\w*|difference\w*|между|between|сравн\w*|compar\w*)\b|\?.*\?",
    re.IGNORECASE | re.DOTALL,
)

DECOMPOSE_PROMPT = """Decide whether a question asks for several different facts, and if so split it into one search per fact. Do not answer it.

It asks for ONE fact, so "several" is false, when there is one question word and the rest only describes what is asked about:
a year, a place, a title, a list of names, a "who", "which" or "after" clause. Most questions are like this.
It asks for SEVERAL facts when it joins two questions ("where and when", "who wrote X and when was Y built"), or compares
things that have to be looked up separately.

In "questions":
- If "several" is false, leave the list empty.
- Otherwise put 2 to {max_parts} sub-questions, only about what was asked. Together they must cover the whole question.
- Each must make sense on its own: repeat names, titles and dates in full instead of "he", "it" or "there".
- For a comparison, ask for the fact about each thing, not which one wins.
- Keep the language of the question and add no facts.

Examples:
Question: Кой вестник издава Христо Ботев през 1874 година, след като Каравелов се отказва от „Независимост“ и спира да пише?
{{"several": false, "questions": []}}
Question: Кой е съставител и редактор на сборника „Българска проза“?
{{"several": false, "questions": []}}
Question: Кога е роден Иван Вазов и кой е написал „Бай Ганьо“?
{{"several": true, "questions": ["Кога е роден Иван Вазов?", "Кой е написал „Бай Ганьо“?"]}}
Question: Which is longer, the Danube or the Rhine?
{{"several": true, "questions": ["How long is the Danube?", "How long is the Rhine?"]}}
Question: Кой връх е по-висок, Мусала или Вихрен, и кога е изкачен Мусала?
{{"several": true, "questions": ["Колко е висок Мусала?", "Колко е висок Вихрен?", "Кога е изкачен Мусала?"]}}

Question: {question}
"""

# "several" comes first, so the model decides before it writes any sub-question
_SCHEMA = {
    "type": "object",
    "properties": {"several": {"type": "boolean"}, "questions": {"type": "array", "items": {"type": "string"}}},
    "required": ["several", "questions"],
}


def decompose(question: str, llm: LLM) -> List[str]:
    """
    The sub-questions of `question`, or [question] if it asks for one thing.
    Splitting only improves the search, so if the model fails or returns something unusable, the question is
    searched as it is.
    """
    if not _MAY_HAVE_PARTS.search(question):
        return [question]
    try:
        # Temperature 0: the same question should always be split the same way
        options = {**getattr(llm, "additional_kwargs", {}), "num_predict": MAX_REPLY_TOKENS}
        reply = llm.model_copy(update={"temperature": 0.0, "additional_kwargs": options}).complete(
            DECOMPOSE_PROMPT.format(question=question, max_parts=MAX_SUB_QUESTIONS), format=_SCHEMA
        ).text
        data = json.loads(reply)
        items = data["questions"] if data["several"] else []
        parts = list(dict.fromkeys(p.strip() for p in items if isinstance(p, str) and p.strip()))
    except Exception as e:
        logger.warning("Could not split the question, searching it as it is: %s", e)
        return [question]
    if not 2 <= len(parts) <= MAX_SUB_QUESTIONS:
        return [question]  # one part: keep the user's own wording
    logger.info("Question split into %d: %s", len(parts), parts)
    return parts


def chunk_key(node: NodeWithScore):
    """What makes two results the same chunk."""
    meta = node.node.metadata
    return meta.get("file_name"), meta.get("chunk_index"), node.node.get_content()


def merge_results(
    parts: Sequence[str],
    results: Sequence[Sequence[NodeWithScore]],
    whole: Sequence[NodeWithScore] = (),
    limit: int = MAX_MERGED_CHUNKS,
) -> List[NodeWithScore]:
    """
    One list from the results of each sub-question and of the whole question (`whole`), taken in turns (the best
    chunk of each, then the second of each, ...) up to `limit`, so a part with weaker matches isn't pushed out by
    the others. A chunk found more than once appears once. Each chunk lists the parts it was found for in
    metadata["sub_questions"] (empty: only the whole question found it), which the app shows but the LLM doesn't see.
    """
    merged: dict = {}
    found_for: dict = {}
    searches = [*zip(parts, results), (None, whole)]
    for rank in range(max(len(nodes) for _, nodes in searches)):
        for part, nodes in searches:
            if rank < len(nodes):
                key = chunk_key(nodes[rank])
                merged.setdefault(key, nodes[rank])
                found_for.setdefault(key, [])
                if part is not None:
                    found_for[key].append(part)
    out = []
    for key, node in list(merged.items())[:limit]:
        node.node.metadata = {**node.node.metadata, SUB_QUESTIONS_KEY: found_for[key]}
        node.node.excluded_llm_metadata_keys = [*node.node.excluded_llm_metadata_keys, SUB_QUESTIONS_KEY]
        out.append(node)
    return out


def parts_instruction(parts: Sequence[str]) -> str:
    """Added to the context prompt of a split question. Braces are doubled: it becomes part of a prompt template."""
    if len(parts) < 2:
        return ""
    listed = "\n".join(f"{i}. {part}" for i, part in enumerate(parts, start=1))
    text = (
        f"\n\nThe question was split into these parts for the search:\n{listed}\n"
        "Make sure none of them is left out, but answer the question the way the user asked it: if it compares "
        "things, first state the fact about each one, then the conclusion. Do not repeat the parts."
    )
    return re.sub(r"([{}])", r"\1\1", text)
