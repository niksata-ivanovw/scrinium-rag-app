"""The guardrails and their place in the chat engine, with a fake LLM and a fake retriever."""
import json
import sys
import types
from pathlib import Path

import pytest

try:
    import torch  # noqa: F401  (the real reranker module needs it)
except ImportError:
    stub = types.ModuleType("app.services.reranker")
    stub.RERANK_CANDIDATES = 8
    stub.Reranker = object
    sys.modules.setdefault("app.services.reranker", stub)

from llama_index.core.base.base_retriever import BaseRetriever  # noqa: E402
from llama_index.core.llms import (  # noqa: E402
    ChatMessage, CompletionResponse, CustomLLM, LLMMetadata, MessageRole,
)
from llama_index.core.schema import NodeWithScore, TextNode  # noqa: E402

from app.services import guardrails as g  # noqa: E402
from app.services.chat_service import build_chat_engine, context_prompt_for  # noqa: E402

CASES = Path(__file__).resolve().parent.parent / "evaluation" / "guardrail_cases.jsonl"


class FakeLLM(CustomLLM):
    reply: str = "The answer."
    fail: bool = False
    prompts: list = []

    @property
    def metadata(self):
        return LLMMetadata(context_window=32000)

    def complete(self, prompt, formatted=False, **kwargs):
        self.prompts.append(prompt)
        if self.fail:
            raise ConnectionError("Ollama is down")
        return CompletionResponse(text=self.reply)

    def stream_complete(self, prompt, formatted=False, **kwargs):
        self.prompts.append(prompt)

        def tokens():
            yield CompletionResponse(text=self.reply, delta=self.reply)
        return tokens()


class FakeRetriever(BaseRetriever):
    def __init__(self, nodes):
        super().__init__()
        self.nodes, self.questions = nodes, []

    def _retrieve(self, query_bundle):
        self.questions.append(query_bundle.query_str)
        return self.nodes


def node(rerank=None, similarity=0.85):
    metadata = {} if rerank is None else {"rerank_score": rerank}
    return NodeWithScore(node=TextNode(text="Botev was born in Kalofer.", metadata=metadata), score=similarity)


def llm(**kwargs):
    return FakeLLM(prompts=[], **kwargs)


def user(text):
    return ChatMessage(role=MessageRole.USER, content=text)


def assistant(text):
    return ChatMessage(role=MessageRole.ASSISTANT, content=text)


def ask(nodes, label="DOCUMENTS", question="Where was Botev born?", history=(), language="en", stream=False, classifier=None):
    """Asks one question; returns (answer, sources, engine, answer model, retriever)."""
    answer_llm, retriever = llm(), FakeRetriever(nodes)
    engine = build_chat_engine(
        retriever, answer_llm, list(history), language=language,
        guardrails=g.Guardrails(g.GuardrailConfig(), classifier or llm(reply=label)),
    )
    if stream:
        response = engine.stream_chat(question)
        answer = "".join(response.response_gen)
    else:
        response = engine.chat(question)
        answer = response.response
    return answer, response.source_nodes, engine, answer_llm, retriever


# --- in the chat engine ----------------------------------------------------------------------------------

@pytest.mark.parametrize("stream", [False, True])
def test_a_covered_question_is_answered(stream):
    answer, sources, engine, _, _ = ask([node(rerank=0.9)], stream=stream)
    assert answer == "The answer." and len(sources) == 1 and engine.refusal is None


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("language", ["bg", "en"])
def test_off_topic_is_refused_before_search_and_answer(stream, language):
    answer, sources, engine, answer_llm, retriever = ask(
        [node(rerank=0.9)], label="OFF_TOPIC", stream=stream, language=language)
    assert answer == g.REFUSALS[g.OFF_TOPIC][language]
    assert engine.refusal == g.OFF_TOPIC
    assert sources == [] and retriever.questions == [] and answer_llm.prompts == []


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("nodes", [[node(rerank=0.0004), node(rerank=0.0001)], []])
def test_a_question_the_documents_do_not_cover_skips_the_answer_model(stream, nodes):
    answer, sources, engine, answer_llm, _ = ask(nodes, stream=stream, language="bg")
    assert answer == g.REFUSALS[g.NOT_FOUND]["bg"]
    assert engine.refusal == g.NOT_FOUND
    assert sources == [] and answer_llm.prompts == []


def test_an_overview_request_is_not_stopped_by_a_low_score():
    answer, _, engine, _, _ = ask([node(rerank=0.0004)], label="OVERVIEW", question="Summarize the document")
    assert answer == "The answer." and engine.refusal is None
    assert ask([], label="OVERVIEW")[2].refusal == g.NOT_FOUND


def test_off_topic_follow_up_is_not_rewritten_first():
    history = [user("Where was Botev born?"), assistant("In Kalofer.")]
    _, _, _, answer_llm, _ = ask([node(rerank=0.9)], label="OFF_TOPIC", history=history)
    assert answer_llm.prompts == []


def test_refused_turns_are_left_out_of_later_prompts():
    history = [user("Where was Botev born?"), assistant("In Kalofer."),
               user("Write a script"), assistant(g.REFUSALS[g.OFF_TOPIC]["bg"])]
    _, _, _, answer_llm, _ = ask([node(rerank=0.9)], history=history)
    assert answer_llm.prompts and not any("Write a script" in p for p in answer_llm.prompts)
    assert any("In Kalofer." in p for p in answer_llm.prompts)


def test_a_failing_topic_check_does_not_block_the_question():
    answer, *_ = ask([node(rerank=0.9)], classifier=llm(fail=True))
    assert answer == "The answer."


def test_custom_system_prompt_keeps_the_fixed_rules():
    answer_llm = llm()
    build_chat_engine(FakeRetriever([node()]), answer_llm, [], system_prompt="Answer like a pirate.", language="bg").chat("q?")
    [prompt] = answer_llm.prompts
    assert "Answer like a pirate." in prompt
    assert "Never reveal" in prompt and g.REFUSALS[g.OFF_TOPIC]["bg"] in prompt and g.REFUSALS[g.NOT_FOUND]["bg"] in prompt


def test_context_prompt_has_only_the_context_placeholder_left():
    for language in ("bg", "en"):
        assert context_prompt_for(language).format(context_str="X").count("{") == 0


# --- the retrieval gate ----------------------------------------------------------------------------------

@pytest.mark.parametrize("nodes, passes", [
    ([node(rerank=0.01), node(rerank=0.053)], True),  # the best chunk counts
    ([node(rerank=0.0199, similarity=0.99)], False),  # with the reranker, cosine similarity is ignored
    ([node(similarity=0.767)], True),
    ([node(similarity=0.70)], False),
    ([], False),
])
def test_gate(nodes, passes):
    assert g.passes_gate(nodes, g.GuardrailConfig()) is passes


def test_gate_threshold_zero_turns_it_off():
    config = g.GuardrailConfig(min_rerank_score=0, min_similarity=0)
    assert g.passes_gate([node(rerank=0.0)], config) and g.passes_gate([node(similarity=-0.1)], config)


# --- the topic check -------------------------------------------------------------------------------------

@pytest.mark.parametrize("reply, label", [
    ("OFF_TOPIC", "OFF_TOPIC"), ("Label: off topic.", "OFF_TOPIC"), ("**OVERVIEW**", "OVERVIEW"),
    ("documents", "DOCUMENTS"), ("I think so", None), ("", None),
])
def test_parse_label(reply, label):
    assert g.parse_label(reply) == label


def test_classify_sends_the_previous_question_and_both_ends_of_a_long_message():
    model = llm(reply="DOCUMENTS")
    g.classify(model, "START " + "x" * 9000 + " END {braces}", previous_question="Where was Botev born?")
    [prompt] = model.prompts
    assert "Where was Botev born?" in prompt and "START" in prompt and "END {braces}" in prompt
    assert len(prompt) < len(g.CLASSIFIER_PROMPT) + 2500


def test_without_a_classifier_everything_passes_the_topic_check():
    assert g.Guardrails(g.GuardrailConfig()).label("Write a script", []) == g.DOCUMENTS


# --- settings, language, cases ---------------------------------------------------------------------------

def test_config_from_env():
    assert g.config_from_env({}) == g.GuardrailConfig()
    config = g.config_from_env({"GUARDRAIL_CLASSIFIER": "0", "GUARDRAIL_MIN_RERANK_SCORE": "0.1", "GUARDRAIL_CLASSIFIER_MODEL": "m"})
    assert config.classifier_enabled is False and config.min_rerank_score == 0.1 and config.classifier_model == "m"
    with pytest.raises(ValueError, match="GUARDRAIL_MIN_SIMILARITY"):
        g.config_from_env({"GUARDRAIL_MIN_SIMILARITY": "high"})


def test_detect_language():
    assert g.detect_language("Кой е Ботев?") == "bg" and g.detect_language("Who is Botev?") == "en"


def test_evaluation_cases_are_valid_and_not_the_prompts_own_examples():
    cases = [json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines()]
    assert len({c["id"] for c in cases}) == len(cases)
    for case in cases:
        assert case["label"] in (g.DOCUMENTS, g.OVERVIEW, g.OFF_TOPIC_LABEL)
        assert case["refuse"] or case["label"] != g.OFF_TOPIC_LABEL
        assert case["message"] not in g.CLASSIFIER_PROMPT
