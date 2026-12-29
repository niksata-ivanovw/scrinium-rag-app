"""
query_decomposition.py - splits a question that asks for several things into sub-questions.

One search for "When was X founded and who designed Y?" returns chunks that match the mix of both, so one half
often gets none. Each sub-question is also searched and reranked on its own, and result_selection.py picks the
chunks for the answer from all the results.
"""
import json
import logging
import re
from typing import List, Sequence

from llama_index.core.llms import LLM

logger = logging.getLogger("rag.decompose")

MAX_SUB_QUESTIONS = 4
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
It is also ONE search when the second part is about whatever the first part finds ("which cities have a port and how big are they").
It asks for SEVERAL facts when it joins two questions ("where and when", "who wrote X and when was Y built"), or compares
things that have to be looked up separately.

In "questions":
- If "several" is false, leave the list empty.
- Otherwise put 2 to {max_parts} sub-questions, only about what was asked. Together they must cover the whole question.
- Each must make sense on its own: repeat names, titles and dates in full instead of "he", "it", "there" or "which of the three".
- For a comparison, ask for the fact about each thing by its name, not which one wins.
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
Question: Коя от реките е най-дълга и коя най-къса: Марица, Искър или Струма?
{{"several": true, "questions": ["Колко е дълга Марица?", "Колко е дълга Искър?", "Колко е дълга Струма?"]}}
Question: Кои градове имат пристанище и колко жители имат?
{{"several": false, "questions": []}}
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


# Words that point at another part of the question ("which of the two is older?"): such a part can't be searched alone
_REFERS_ELSEWHERE = re.compile(
    r"\b(от (двете|двамата|двата|трите|тримата)|тези|този|тази|това|these|those|this|of the (two|three))\b", re.IGNORECASE
)


def stands_alone(part: str, question: str) -> bool:
    """False if the part refers to something it doesn't name. The user's own words ("this contract") are fine."""
    return all(m.group(0).casefold() in question.casefold() for m in _REFERS_ELSEWHERE.finditer(part))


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
        parts = [p for p in parts if stands_alone(p, question)]
    except Exception as e:
        logger.warning("Could not split the question, searching it as it is: %s", e)
        return [question]
    if not 2 <= len(parts) <= MAX_SUB_QUESTIONS:
        return [question]  # one part: keep the user's own wording
    logger.info("Question split into %d: %s", len(parts), parts)
    return parts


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
