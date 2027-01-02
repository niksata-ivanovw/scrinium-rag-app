"""The second search round and fitting the excerpts into the context window. No database or model needed."""
import json
from types import SimpleNamespace

import pytest
from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.llms import LLMMetadata, MockLLM
from llama_index.core.schema import MetadataMode
from pydantic import PrivateAttr

from app.schemas.query import ChunkSource
from app.services import guardrails as guards
from app.services.chat_service import ANSWER_TOKENS, build_chat_engine, context_text, count_tokens, fit_to_budget, sources_to_nodes
from app.services.follow_up_search import (
    CLEAR_MATCH, FOLLOW_UP_KEY, MAX_FOLLOW_UP_CHUNKS, add_follow_up, follow_up_query, has_clear_match,
)
from app.services.result_selection import FOUND_FOR_KEY

QUESTION = "Къде е роден авторът на „Вяра“?"
QUERY = "Къде е роден Никола Вапцаров?"


class FakeLLM:
    """Returns a fixed reply (or raises it) and keeps the messages it got."""

    def __init__(self, missing="", query="", raw=None):
        self.reply = raw if raw is not None else json.dumps({"missing": missing, "query": query}, ensure_ascii=False)
        self.messages = []

    def model_copy(self, update):
        assert update["temperature"] == 0.0 and update["additional_kwargs"]["num_predict"] > 0
        return self

    def chat(self, messages, **kwargs):
        self.messages.append(messages)
        if isinstance(self.reply, Exception):
            raise self.reply
        return SimpleNamespace(message=SimpleNamespace(content=self.reply))


def node(name, text=None, **meta):
    return sources_to_nodes([
        ChunkSource(content=text or f"text {name}", similarity_score=0.5, metadata={"file_name": name, "chunk_index": 0, **meta})
    ])[0]


def names(nodes):
    return [n.node.metadata["file_name"] for n in nodes]


# --- follow_up_query -------------------------------------------------------------------------------------

def test_returns_the_query_for_the_missing_fact():
    assert follow_up_query(QUESTION, "excerpts", [QUESTION], FakeLLM("родното място", QUERY)) == QUERY


@pytest.mark.parametrize("llm", [
    FakeLLM("", ""),
    FakeLLM("", QUERY),                       # nothing named as missing
    FakeLLM("родното място", " "),
    FakeLLM("родното място", QUESTION.upper()),  # would only repeat the first search
    FakeLLM(raw="not json"), FakeLLM(raw="[]"), FakeLLM(raw='{"missing": "a"}'), FakeLLM(raw='{"missing": 1, "query": 2}'),
    FakeLLM(raw=TimeoutError("timed out")),
])
def test_no_second_search(llm):
    assert follow_up_query(QUESTION, "excerpts", [QUESTION], llm) is None


# --- add_follow_up ---------------------------------------------------------------------------------------

def test_adds_only_new_chunks_and_marks_them():
    merged = add_follow_up([node("a"), node("b")], [node("b"), node("c")], QUERY)
    assert names(merged) == ["a", "b", "c"]
    assert [n.node.metadata.get(FOLLOW_UP_KEY) for n in merged] == [None, None, QUERY]
    assert QUERY not in merged[-1].node.get_content(MetadataMode.LLM)


def test_the_second_search_adds_a_limited_number():
    merged = add_follow_up([node("a")], [node(f"b{i}") for i in range(6)], QUERY)
    assert names(merged) == ["a", *(f"b{i}" for i in range(MAX_FOLLOW_UP_CHUNKS))]


# --- fit_to_budget ---------------------------------------------------------------------------------------

def test_everything_is_kept_when_it_fits():
    nodes = [node("a"), node("b")]
    assert fit_to_budget(nodes, 10_000) == nodes


def test_weakest_chunks_go_first_and_the_second_search_stays():
    text = "дума " * 100
    nodes = [node("a1", text), node("a2", text), node("a3", text), node("b1", text, **{FOLLOW_UP_KEY: QUERY})]
    two = count_tokens(context_text([nodes[0], nodes[3]]))
    assert names(fit_to_budget(nodes, two)) == ["a1", "b1"]
    assert names(fit_to_budget(nodes, 1)) == ["a1"]  # one chunk always stays


# --- the chat engine -------------------------------------------------------------------------------------

class FakeRetriever(BaseRetriever):
    def __init__(self, results):
        super().__init__()
        self.results, self.queries = results, []

    def _retrieve(self, query_bundle):
        self.queries.append(query_bundle.query_str)
        return self.results(query_bundle.query_str)


def test_engine_searches_at_most_twice():
    retriever = FakeRetriever(lambda query: [node(query)])
    llm = FakeLLM("родното място", QUERY)
    response = build_chat_engine(retriever, MockLLM(), [], follow_up_llm=llm).chat(QUESTION)
    assert retriever.queries == [QUESTION, QUERY]
    assert len(llm.messages) == 1
    assert names(response.source_nodes) == [QUESTION, QUERY]
    # The check sees the same beginning as the answer prompt (MockLLM answers with its prompt), so Ollama can reuse it
    assert llm.messages[0][0].content in response.response


@pytest.mark.parametrize("llm", [None, FakeLLM("", "")])
def test_engine_searches_once_when_nothing_is_missing(llm):
    retriever = FakeRetriever(lambda query: [node(query)])
    build_chat_engine(retriever, MockLLM(), [], follow_up_llm=llm).chat(QUESTION)
    assert retriever.queries == [QUESTION]


def test_engine_does_not_check_without_results():
    llm = FakeLLM("всичко", QUERY)
    build_chat_engine(FakeRetriever(lambda query: []), MockLLM(), [], follow_up_llm=llm)._get_nodes(QUESTION)
    assert llm.messages == []


def test_clear_match_needs_one_high_reranker_score():
    assert has_clear_match([node("a", rerank_score=0.2), node("b", rerank_score=CLEAR_MATCH)])
    assert not has_clear_match([node("a", rerank_score=CLEAR_MATCH - 0.01)])
    assert not has_clear_match([node("a")])  # no reranker: always check
    assert not has_clear_match([])


def test_engine_skips_the_check_after_a_clear_match():
    llm = FakeLLM("родното място", QUERY)
    retriever = FakeRetriever(lambda query: [node(query, rerank_score=0.999)])
    build_chat_engine(retriever, MockLLM(), [], follow_up_llm=llm).chat(QUESTION)
    assert retriever.queries == [QUESTION] and llm.messages == []


@pytest.mark.parametrize("second_part, clear", [(0.999, True), (0.3, False)])
def test_split_question_needs_a_clear_match_for_every_part(second_part, clear):
    nodes = [node("a", rerank_score=0.999, **{FOUND_FOR_KEY: "one"}), node("b", rerank_score=second_part, **{FOUND_FOR_KEY: "two"})]
    assert has_clear_match(nodes, ["one", "two"]) is clear


@pytest.mark.parametrize("score, label, answered", [(0.001, "DOCUMENTS", False), (0.001, "OVERVIEW", True), (0.5, "OFF_TOPIC", False)])
def test_no_second_search_after_a_refusal_or_for_an_overview(score, label, answered):
    llm = FakeLLM("родното място", QUERY)
    topic = SimpleNamespace(complete=lambda prompt: SimpleNamespace(text=label))
    engine = build_chat_engine(FakeRetriever(lambda query: [node(query, rerank_score=score)]), MockLLM(), [],
                               follow_up_llm=llm, guardrails=guards.Guardrails(guards.GuardrailConfig(), topic))
    engine.chat(QUESTION)
    assert llm.messages == [] and (engine.refusal is None) is answered


class CountingLLM(MockLLM):
    window: int = 4096
    _prompts: list = PrivateAttr(default_factory=list)

    @property
    def metadata(self):
        return LLMMetadata(context_window=self.window, num_output=256)

    def complete(self, prompt, *args, **kwargs):
        self._prompts.append(prompt)
        return super().complete(prompt, *args, **kwargs)


def test_long_excerpts_are_trimmed_to_one_llm_call():
    llm = CountingLLM()
    retriever = FakeRetriever(lambda query: [node(f"f{i}", "дълъг откъс " * 150) for i in range(10)])
    response = build_chat_engine(retriever, llm, []).chat(QUESTION)
    assert 1 < len(response.source_nodes) < 10
    assert len(llm._prompts) == 1
    assert count_tokens(llm._prompts[0]) <= llm.window - ANSWER_TOKENS + 50  # role names are not in the estimate
