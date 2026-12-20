"""Splitting questions, merging the results, and the prompt for split questions. No database or model needed."""
import json
from types import SimpleNamespace

import pytest
from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.llms import MockLLM
from llama_index.core.schema import MetadataMode, NodeWithScore, TextNode

from app.services.chat_service import build_chat_engine
from app.services.query_decomposition import (
    MAX_MERGED_CHUNKS, SUB_QUESTIONS_KEY, decompose, merge_results, parts_instruction,
)

TWO = "Кога е роден Вазов и кой е написал „Бай Ганьо“?"
PARTS = ["Кога е роден Вазов?", "Кой е написал „Бай Ганьо“?"]


class FakeLLM:
    """Returns a fixed reply (or raises it) and counts the calls."""

    def __init__(self, reply):
        self.reply, self.calls = reply, 0

    def model_copy(self, update):
        assert update["temperature"] == 0.0 and update["additional_kwargs"]["num_predict"] > 0
        return self

    def complete(self, prompt, **kwargs):
        self.calls += 1
        if isinstance(self.reply, Exception):
            raise self.reply
        return SimpleNamespace(text=self.reply)


def reply(several, *questions):
    return json.dumps({"several": several, "questions": list(questions)}, ensure_ascii=False)


def node(name, text=None):
    return NodeWithScore(node=TextNode(text=text or f"text {name}", metadata={"file_name": name, "chunk_index": 0}), score=0.5)


def names(nodes):
    return [n.node.metadata["file_name"] for n in nodes]


# --- decompose -------------------------------------------------------------------------------------------

def test_question_with_two_parts_is_split():
    assert decompose(TWO, FakeLLM(reply(True, *PARTS))) == PARTS


def test_plain_question_skips_the_llm():
    llm = FakeLLM(reply(True, *PARTS))
    assert decompose("Кога е роден Вазов?", llm) == ["Кога е роден Вазов?"]
    assert llm.calls == 0


@pytest.mark.parametrize("bad", [
    reply(False, "Преформулиран въпрос?"),           # one thing: keep the user's wording
    reply(False),
    reply(False, *PARTS),
    '{"several": true, "questions": ["cut off',       # stopped at MAX_REPLY_TOKENS
    reply(True, PARTS[0]),
    reply(True, PARTS[0], PARTS[0], " "),            # duplicates and blanks don't count
    reply(True, "a", "b", "c", "d", "e"),            # more than MAX_SUB_QUESTIONS
    "not json", "{}", "[]",
    TimeoutError("timed out"),
])
def test_falls_back_to_the_question_itself(bad):
    assert decompose(TWO, FakeLLM(bad)) == [TWO]


# --- merge_results ---------------------------------------------------------------------------------------

def test_parts_and_whole_question_take_turns():
    merged = merge_results(PARTS, [[node("a1"), node("a2")], [node("b1")]], [node("w1"), node("w2")])
    assert names(merged) == ["a1", "b1", "w1", "a2", "w2"]


def test_repeated_chunk_appears_once_with_every_part_that_found_it():
    merged = merge_results(PARTS, [[node("x"), node("a")], [node("x")]], [node("w")])
    found = {n.node.metadata["file_name"]: n.node.metadata[SUB_QUESTIONS_KEY] for n in merged}
    assert found == {"x": PARTS, "w": [], "a": [PARTS[0]]}


def test_merge_is_capped_but_keeps_every_part():
    merged = merge_results(PARTS, [[node(f"a{i}") for i in range(10)], [node("b")]], [])
    assert len(merged) == MAX_MERGED_CHUNKS
    assert "b" in names(merged)


def test_merge_without_results():
    assert merge_results(PARTS, [[], []], []) == []


def test_llm_does_not_see_the_sub_questions_of_a_chunk():
    merged = merge_results(PARTS, [[node("a")], []])
    assert PARTS[0] not in merged[0].node.get_content(MetadataMode.LLM)


# --- the chat engine -------------------------------------------------------------------------------------

class FakeRetriever(BaseRetriever):
    def __init__(self):
        super().__init__()
        self.queries = []

    def _retrieve(self, query_bundle):
        self.queries.append(query_bundle.query_str)
        return [node(query_bundle.query_str)]


def ask(question, decompose_llm):
    retriever = FakeRetriever()
    engine = build_chat_engine(retriever, MockLLM(), [], decompose_llm=decompose_llm)
    response = engine.chat(question)
    return retriever.queries, response  # MockLLM answers with the prompt it got


def test_engine_searches_each_part_and_lists_the_parts_in_the_prompt():
    queries, response = ask(TWO, FakeLLM(reply(True, *PARTS)))
    assert queries == [TWO, *PARTS]
    assert len(response.source_nodes) == 3
    assert f"1. {PARTS[0]}\n2. {PARTS[1]}" in response.response


@pytest.mark.parametrize("llm", [None, FakeLLM(reply(False, TWO))])
def test_engine_searches_once_when_not_split(llm):
    queries, response = ask(TWO, llm)
    assert queries == [TWO]
    assert "was split into these parts" not in response.response


def test_braces_in_a_sub_question_do_not_break_the_prompt():
    parts = ["What does {x} mean?", "And {{y}}?"]
    _, response = ask("What does {x} mean and {{y}}?", FakeLLM(reply(True, *parts)))
    assert parts[0] in response.response and parts[1] in response.response
    assert parts_instruction(["one"]) == ""
