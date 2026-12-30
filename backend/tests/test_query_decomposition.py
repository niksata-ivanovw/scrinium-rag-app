"""Splitting questions, and what the chat engine does with a split one. No database or model needed."""
import json
import sys
import types
from types import SimpleNamespace

import pytest

try:
    import torch  # noqa: F401  (the real reranker module needs it)
except ImportError:
    stub = types.ModuleType("app.services.reranker")
    stub.RERANK_CANDIDATES = 8
    stub.Reranker = object
    sys.modules.setdefault("app.services.reranker", stub)

from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.llms import MockLLM
from llama_index.core.schema import NodeWithScore, TextNode

from app.services.chat_service import build_chat_engine
from app.services import guardrails as guards
from app.services.query_decomposition import decompose, parts_instruction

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


@pytest.mark.parametrize("parts, expected", [
    (["Колко е висок Мусала?", "Колко е висок Вихрен?", "Кой от двата е по-висок?"], ["Колко е висок Мусала?", "Колко е висок Вихрен?"]),
    (["Кои градове имат пристанище?", "Колко жители имат тези градове?"], None),
])
def test_parts_that_refer_to_another_part_are_dropped(parts, expected):
    question = "Кой е по-висок, Мусала или Вихрен?"
    assert decompose(question, FakeLLM(reply(True, *parts))) == (expected or [question])


def test_the_users_own_reference_is_kept():
    question = "What does this contract say about rent and about deposits?"
    parts = ["What does this contract say about rent?", "What does this contract say about deposits?"]
    assert decompose(question, FakeLLM(reply(True, *parts))) == parts


# --- the chat engine -------------------------------------------------------------------------------------

class FakeRetriever(BaseRetriever):
    def __init__(self):
        super().__init__()
        self.queries = []

    def _retrieve(self, query_bundle):
        self.queries.append(query_bundle.query_str)
        return [node(query_bundle.query_str)]

    def retrieve_parts(self, question, parts):
        self.queries.extend([question, *parts])
        return [node(q) for q in [question, *parts]]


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


def test_an_overview_request_is_not_split():
    retriever, splitter = FakeRetriever(), FakeLLM(reply(True, *PARTS))
    config = guards.GuardrailConfig()
    label = type("Label", (), {"complete": lambda self, prompt: SimpleNamespace(text="OVERVIEW")})()
    engine = build_chat_engine(retriever, MockLLM(), [], decompose_llm=splitter,
                               guardrails=guards.Guardrails(config, label))
    engine.chat("Summarize the first and the second document")
    assert splitter.calls == 0 and len(retriever.queries) == 1
