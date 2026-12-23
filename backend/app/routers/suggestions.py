import logging
from typing import Literal

from fastapi import APIRouter, Depends
from llama_index.llms.ollama import Ollama

from app.dependencies import DatabasePool, get_db_pool, get_llm_client
from app.schemas.suggestions import SuggestedQuestionItem, SuggestionsResponse
from app.security import get_current_user_id
from app.services import llm_models, suggested_questions, user_settings

logger = logging.getLogger("rag.suggestions")

router = APIRouter(prefix="/suggestions", tags=["Chats"])


@router.get("", response_model=SuggestionsResponse, summary="Suggested first questions, written from the user's documents")
def get_suggestions(
        language: Literal["bg", "en"] = "bg",
        user_id: int = Depends(get_current_user_id),
        db_pool: DatabasePool = Depends(get_db_pool),
        llm: Ollama = Depends(get_llm_client),
):
    """
    Up to 3 questions that the user's documents can answer, in the interface language. They are saved, so only the
    first request after a document is uploaded or deleted waits for the model.
    """
    try:
        # The model the user's answers are written with, so Ollama doesn't have to load a second one
        answer_model = user_settings.get(db_pool, user_id).answer_model
        if answer_model:
            llm = llm_models.make_llm(answer_model)
        questions = suggested_questions.get_or_generate(db_pool, llm, user_id, language)
    except suggested_questions.NoDocumentsError:
        return SuggestionsResponse(status="no_documents")
    except Exception:
        # Suggestions are optional: the page shows general questions instead of an error
        logger.exception("Could not generate suggested questions (user %s)", user_id)
        return SuggestionsResponse(status="unavailable")
    if not questions:
        return SuggestionsResponse(status="unavailable")
    return SuggestionsResponse(
        status="ready",
        questions=[SuggestedQuestionItem(question=q.question, document_id=q.document_id) for q in questions],
    )
