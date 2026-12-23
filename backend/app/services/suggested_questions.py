"""
Suggested questions for a new chat, written by the local LLM from the user's own documents.

Each question comes from one excerpt (chunk), so the documents are known to answer it. Excerpts are picked at
random, from as many different documents as possible. The result is saved per user and language (table
`suggested_questions`) and reused until the set of indexed documents changes.
"""
import hashlib
import logging
import re
import threading
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import psycopg2.extras
from llama_index.core.llms import LLM

from app.dependencies import DatabasePool

logger = logging.getLogger("rag.suggestions")

QUESTION_COUNT = 3
# LLM calls per generation; the extra ones replace answers that were not a usable question
MAX_ATTEMPTS = 6
# Shorter chunks (a lone heading, a page number) are only used if a document has nothing longer
MIN_EXCERPT_CHARS = 200
MIN_QUESTION_CHARS = 10
MAX_QUESTION_CHARS = 160

LANGUAGE_NAMES = {"bg": "Bulgarian", "en": "English"}

PROMPT = """Below is an excerpt from the document "{filename}".

<excerpt>
{content}
</excerpt>

Write ONE short question in {language} that a reader could ask and that this excerpt answers.
- Write in {language} even if the excerpt is in another language.
- The question must make sense on its own: name the person, work, place or topic it is about.
- Do not mention "the excerpt", "the passage" or the file name.
- At most 15 words.
{avoid}Reply with the question only, without quotes, numbering or explanation."""


class NoDocumentsError(Exception):
    """The user has no documents with indexed text."""


@dataclass
class SuggestedQuestion:
    question: str
    document_id: int


@dataclass
class Excerpt:
    document_id: int
    filename: str
    content: str


# One generation at a time per user and language: a second tab waits for the first and then reads its result
_locks: Dict[Tuple[int, str], threading.Lock] = {}
_locks_guard = threading.Lock()


def _lock_for(user_id: int, language: str) -> threading.Lock:
    with _locks_guard:
        return _locks.setdefault((user_id, language), threading.Lock())


def get_or_generate(db_pool: DatabasePool, llm: LLM, user_id: int, language: str) -> List[SuggestedQuestion]:
    """
    The saved questions if they fit the current documents, otherwise new ones. May return fewer than
    QUESTION_COUNT (or none) if the model doesn't write usable questions. Raises NoDocumentsError without
    documents, and passes on the LLM's error if it can't be reached.
    """
    key = _documents_key(db_pool, user_id)
    cached = _load(db_pool, user_id, language, key)
    if cached:
        return cached

    with _lock_for(user_id, language):
        key = _documents_key(db_pool, user_id)
        cached = _load(db_pool, user_id, language, key)
        if cached:
            return cached
        questions = generate(llm, _pick_excerpts(db_pool, user_id), language)
        if questions:
            _save(db_pool, user_id, language, key, questions)
        return questions


def generate(llm: LLM, excerpts: List[Excerpt], language: str) -> List[SuggestedQuestion]:
    questions: List[SuggestedQuestion] = []
    if not excerpts:
        return questions
    for attempt in range(MAX_ATTEMPTS):
        excerpt = excerpts[attempt % len(excerpts)]
        prompt = PROMPT.format(
            filename=excerpt.filename,
            content=excerpt.content,
            language=LANGUAGE_NAMES[language],
            avoid="".join(f"- Ask about something other than: {q.question}\n" for q in questions),
        )
        question = clean_question(llm.complete(prompt).text, language)
        if question is None or question.casefold() in {q.question.casefold() for q in questions}:
            logger.info("Attempt %d gave no usable question", attempt + 1)
            continue
        questions.append(SuggestedQuestion(question, excerpt.document_id))
        if len(questions) == QUESTION_COUNT:
            break
    return questions


_LIST_MARKER = re.compile(r"^(?:[-*•]|\d+[.)])\s+")
_MENTIONS_EXCERPT = re.compile(r"откъс|пасаж|excerpt|passage", re.IGNORECASE)
_CYRILLIC = re.compile(r"[а-я]", re.IGNORECASE)


def clean_question(text: str, language: str) -> Optional[str]:
    """The first question in the model's reply without list markers and quotes, or None if there is no usable one."""
    for line in text.splitlines():
        line = _LIST_MARKER.sub("", line.strip()).strip("*\"'„“”«» ")
        if not line.endswith("?") or not MIN_QUESTION_CHARS <= len(line) <= MAX_QUESTION_CHARS:
            continue
        if _MENTIONS_EXCERPT.search(line):
            continue
        # Names may be in the other alphabet, so only the first letter tells the language of the question
        first_letter = next((ch for ch in line if ch.isalpha()), "")
        if bool(_CYRILLIC.match(first_letter)) != (language == "bg"):
            continue
        return line
    return None


def _documents_key(db_pool: DatabasePool, user_id: int) -> str:
    conn = db_pool.get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT d.id FROM documents d
                WHERE d.user_id = %s AND EXISTS (SELECT 1 FROM document_chunks c WHERE c.document_id = d.id)
                ORDER BY d.id
                """,
                (user_id,),
            )
            ids = [row[0] for row in cur.fetchall()]
    finally:
        db_pool.release_connection(conn)
    if not ids:
        raise NoDocumentsError()
    return hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()


def _pick_excerpts(db_pool: DatabasePool, user_id: int) -> List[Excerpt]:
    """Random chunks: one from each document first, then a second one from each, and so on."""
    conn = db_pool.get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT document_id, filename, content FROM (
                    SELECT d.id AS document_id, d.filename, c.content,
                           row_number() OVER (
                               PARTITION BY d.id ORDER BY (char_length(c.content) >= %s) DESC, random()
                           ) AS nth
                    FROM documents d
                    JOIN document_chunks c ON c.document_id = d.id
                    WHERE d.user_id = %s
                ) picked
                ORDER BY nth, random()
                LIMIT %s
                """,
                (MIN_EXCERPT_CHARS, user_id, MAX_ATTEMPTS),
            )
            return [Excerpt(*row) for row in cur.fetchall()]
    finally:
        db_pool.release_connection(conn)


def _load(db_pool: DatabasePool, user_id: int, language: str, key: str) -> List[SuggestedQuestion]:
    conn = db_pool.get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT questions FROM suggested_questions WHERE user_id = %s AND language = %s AND documents_key = %s",
                (user_id, language, key),
            )
            row = cur.fetchone()
            return [SuggestedQuestion(**q) for q in row[0]] if row else []
    finally:
        db_pool.release_connection(conn)


def _save(db_pool: DatabasePool, user_id: int, language: str, key: str, questions: List[SuggestedQuestion]) -> None:
    conn = db_pool.get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO suggested_questions (user_id, language, documents_key, questions)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (user_id, language) DO UPDATE
                SET documents_key = EXCLUDED.documents_key, questions = EXCLUDED.questions, created_at = now()
                """,
                (user_id, language, key, psycopg2.extras.Json([asdict(q) for q in questions])),
            )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        db_pool.release_connection(conn)
