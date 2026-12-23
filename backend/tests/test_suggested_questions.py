"""Suggested questions: cleaning the model's reply, choosing questions and the cache, with a fake LLM."""
from types import SimpleNamespace

import pytest

from app.services import suggested_questions as sq
from app.services.suggested_questions import Excerpt, SuggestedQuestion, clean_question, generate


class FakeLLM:
    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def complete(self, prompt):
        self.prompts.append(prompt)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(text=reply)


def excerpts(n):
    return [Excerpt(i, f"doc{i}.pdf", f"content {i}") for i in range(1, n + 1)]


@pytest.mark.parametrize("reply, expected", [
    ("Кога е роден Иван Вазов?", "Кога е роден Иван Вазов?"),
    ("1. „Кога е роден Иван Вазов?“", "Кога е роден Иван Вазов?"),
    ("Ето въпрос:\n\n- **Кога е роден Иван Вазов?**", "Кога е роден Иван Вазов?"),
    ("Какво е Red Bull Cliff Diving и къде се провежда?", "Какво е Red Bull Cliff Diving и къде се провежда?"),
    ("When was Ivan Vazov born?", None),
    ("За какво се говори в откъса?", None),
    ("Иван Вазов е роден в Сопот.", None),
    ("Защо?", None),
    ("А" * 200 + "?", None),
    ("", None),
])
def test_clean_question_bulgarian(reply, expected):
    assert clean_question(reply, "bg") == expected


def test_clean_question_english():
    assert clean_question('"When was Vazov born?"', "en") == "When was Vazov born?"
    assert clean_question("When was Вазов born?", "en") == "When was Вазов born?"
    assert clean_question("Кога е роден Вазов?", "en") is None


def test_one_question_per_document():
    llm = FakeLLM("Какво е първото нещо?", "Какво е второто нещо?", "Какво е третото нещо?")
    result = generate(llm, excerpts(5), "bg")
    assert [q.document_id for q in result] == [1, 2, 3]
    assert "Bulgarian" in llm.prompts[0] and "content 1" in llm.prompts[0]
    assert "Какво е първото нещо?" in llm.prompts[1]


def test_bad_and_repeated_replies_are_replaced():
    llm = FakeLLM("Какво е първото нещо?", "какво е първото нещо?", "Не знам.", "Какво е второто нещо?",
                  "Какво е третото нещо?")
    result = generate(llm, excerpts(1), "bg")
    assert [q.question for q in result] == ["Какво е първото нещо?", "Какво е второто нещо?", "Какво е третото нещо?"]


def test_gives_up_after_max_attempts():
    llm = FakeLLM(*["Не знам."] * 10)
    assert generate(llm, excerpts(2), "bg") == []
    assert len(llm.prompts) == sq.MAX_ATTEMPTS


@pytest.fixture
def store(monkeypatch):
    """Replaces the SQL functions with a dict; `store.key` is the current set of documents."""
    state = SimpleNamespace(key="docs-1", rows={})
    monkeypatch.setattr(sq, "_documents_key", lambda pool, user_id: state.key)
    monkeypatch.setattr(sq, "_pick_excerpts", lambda pool, user_id: excerpts(3))
    monkeypatch.setattr(sq, "_load", lambda pool, user, lang, key: state.rows.get((user, lang, key), []))
    monkeypatch.setattr(sq, "_save", lambda pool, user, lang, key, q: state.rows.__setitem__((user, lang, key), q))
    return state


def test_saved_questions_are_reused_until_the_documents_change(store):
    first = FakeLLM("Какво е първото нещо?", "Какво е второто нещо?", "Какво е третото нещо?")
    questions = sq.get_or_generate(None, first, 1, "bg")
    assert sq.get_or_generate(None, FakeLLM(), 1, "bg") == questions  # the LLM is not called

    store.key = "docs-2"
    second = FakeLLM("Какво е ново едно?", "Какво е ново две?", "Какво е ново три?")
    assert sq.get_or_generate(None, second, 1, "bg")[0] == SuggestedQuestion("Какво е ново едно?", 1)


def test_nothing_is_saved_when_the_llm_fails(store):
    with pytest.raises(ConnectionError):
        sq.get_or_generate(None, FakeLLM("Какво е първото нещо?", ConnectionError("Ollama")), 1, "bg")
    assert store.rows == {}
