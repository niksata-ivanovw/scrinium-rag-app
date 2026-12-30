import json
import logging
from typing import AsyncIterator, List, Optional

import anyio
from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool
from llama_index.core.chat_engine.types import StreamingAgentChatResponse
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.llms.ollama import Ollama

from app.dependencies import DatabasePool, get_db_pool, get_embed_model, get_follow_up_enabled, get_guardrail_config, get_llm_client, get_quota_min_score, get_reranker
from app.schemas.query import QueryRequest, QueryResponse
from app.security import get_current_user_id
from app.services import chat_history, llm_models, user_settings
from app.services.chat_service import HybridRetriever, PgVectorRetriever, build_chat_engine, node_to_source
from app.services.guardrails import GuardrailConfig, Guardrails, detect_language
from app.services.retriever import VectorRetrieverService

logger = logging.getLogger("rag.query")

router = APIRouter(prefix="/query", tags=["Query"])

BUSY_RESPONSE = {
    404: {"description": "No such chat (or it belongs to another account)"},
    409: {"description": "An answer for this account is still being generated (e.g. in another tab or chat)"},
}


def get_condense_llm(request: Request) -> Ollama:
    return request.app.state.condense_llm


def _start_turn(request: QueryRequest, user_id: int, db_pool: DatabasePool) -> chat_history.Turn:
    """Saves the question and reserves the answer in the requested chat, which must belong to the account."""
    try:
        return chat_history.start_turn(
            db_pool, user_id, request.session_id, request.question, request.document_ids,
            regenerate=request.regenerate,
        )
    except chat_history.SessionNotFoundError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chat not found.")
    except chat_history.ChatBusyError:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Another answer is still being generated for this account. Wait for it to finish or stop it.",
        )


def _make_engine(request: QueryRequest, user_id: int, turn: chat_history.Turn, db_pool, embed_model, llm, condense_llm,
                 reranker, guardrail_config: GuardrailConfig, quota_min_score: Optional[float] = None,
                 follow_up: bool = True):
    """The chat engine for this question, set up with the user's settings (Settings page)."""
    settings = user_settings.get(db_pool, user_id)
    if settings.answer_model:
        # The user picked another installed model; it also rewrites follow-ups, so only one model is loaded
        llm = condense_llm = llm_models.make_llm(settings.answer_model)
    retriever_class = HybridRetriever if settings.hybrid_enabled else PgVectorRetriever
    retriever = retriever_class(
        VectorRetrieverService(db_pool, embed_model),
        user_id=user_id,
        top_k=request.top_k or settings.top_k,
        document_ids=request.document_ids,
        reranker=reranker if settings.rerank_enabled else None,
        quota_min_score=quota_min_score,
        more_for_lists=True,
    )
    classifier_llm = None
    if guardrail_config.classifier_enabled:
        classifier_llm = llm_models.make_classifier_llm(
            guardrail_config.classifier_model or settings.answer_model or llm_models.DEFAULT_ANSWER_MODEL
        )
    return build_chat_engine(
        retriever,
        llm,
        turn.history,
        condense_llm=condense_llm,
        document_ids=request.document_ids,
        system_prompt=settings.system_prompt,
        guardrails=Guardrails(guardrail_config, classifier_llm),
        language=request.language or detect_language(request.question),
        decompose_llm=condense_llm if settings.decompose_enabled else None,
        follow_up_llm=condense_llm if follow_up else None,
    )


def _finish(db_pool: DatabasePool, turn: chat_history.Turn, content: str, state: str,
            sources: Optional[List[dict]] = None, error: Optional[str] = None) -> None:
    try:
        chat_history.finish_turn(db_pool, turn.assistant_message_id, content, state, sources, error)
    except Exception:
        # The answer was already delivered; a failed save must not turn it into an error
        logger.exception("Could not save the answer %s", turn.assistant_message_id)


def _ndjson(event: dict) -> str:
    return json.dumps(event, ensure_ascii=False) + "\n"


@router.post("", response_model=QueryResponse, responses=BUSY_RESPONSE)
def handle_query(
        request: QueryRequest,
        user_id: int = Depends(get_current_user_id),
        db_pool: DatabasePool = Depends(get_db_pool),
        embed_model: BaseEmbedding = Depends(get_embed_model),
        reranker=Depends(get_reranker),
        llm: Ollama = Depends(get_llm_client),
        condense_llm: Ollama = Depends(get_condense_llm),
        guardrail_config: GuardrailConfig = Depends(get_guardrail_config),
        quota_min_score: Optional[float] = Depends(get_quota_min_score),
        follow_up: bool = Depends(get_follow_up_enabled),
):
    """Non-streaming variant: returns the whole answer at once."""
    turn = _start_turn(request, user_id, db_pool)
    try:
        engine = _make_engine(request, user_id, turn, db_pool, embed_model, llm, condense_llm, reranker,
                              guardrail_config, quota_min_score, follow_up)
        response = engine.chat(request.question)
        sources = [node_to_source(n) for n in response.source_nodes]
    except Exception as e:
        _finish(db_pool, turn, "", "error", error=str(e))
        raise HTTPException(status_code=500, detail=f"Error while processing the question: {str(e)}")
    _finish(db_pool, turn, response.response, "complete", [s.model_dump() for s in sources])
    return QueryResponse(question=request.question, answer=response.response, sources=sources)


@router.post("/stream", responses=BUSY_RESPONSE)
def handle_query_stream(
        request: QueryRequest,
        http_request: Request,
        user_id: int = Depends(get_current_user_id),
        db_pool: DatabasePool = Depends(get_db_pool),
        embed_model: BaseEmbedding = Depends(get_embed_model),
        reranker=Depends(get_reranker),
        llm: Ollama = Depends(get_llm_client),
        condense_llm: Ollama = Depends(get_condense_llm),
        guardrail_config: GuardrailConfig = Depends(get_guardrail_config),
        quota_min_score: Optional[float] = Depends(get_quota_min_score),
        follow_up: bool = Depends(get_follow_up_enabled),
):
    """
    Streams the answer as NDJSON, one JSON object per line:
      {"type": "sources", "sources": [...]}   once, before generation
      {"type": "token", "content": "..."}      for each generated token
      {"type": "done"}                         at the end
      {"type": "error", "detail": "..."}       if generation fails mid-stream

    The question and the answer are saved in the chat `session_id` of the account. If the client disconnects
    (e.g. the user pressed "Stop"), generation is cancelled and the part sent so far is saved as 'stopped'.
    A question the guardrails refuse (app/services/guardrails.py) is a normal answer: no sources and one token.
    """
    turn = _start_turn(request, user_id, db_pool)

    # Retrieval and prompt setup run here, so failures still return a proper HTTP error.
    try:
        engine = _make_engine(request, user_id, turn, db_pool, embed_model, llm, condense_llm, reranker,
                              guardrail_config, quota_min_score, follow_up)
        response: StreamingAgentChatResponse = engine.stream_chat(request.question)
    except Exception as e:
        _finish(db_pool, turn, "", "error", error=str(e))
        raise HTTPException(status_code=500, detail=f"Error while processing the question: {str(e)}")

    async def event_stream() -> AsyncIterator[str]:
        tokens = response.response_gen  # blocking generator, so each next() runs in the threadpool
        sent: List[str] = []
        sources: List[dict] = []
        state, error = "stopped", None  # stays 'stopped' unless the answer completes or fails
        try:
            sources = [node_to_source(n).model_dump() for n in response.source_nodes]
            yield _ndjson({"type": "sources", "sources": sources})
            while True:
                # Starlette only notices a disconnect when a write fails; check explicitly instead
                if await http_request.is_disconnected():
                    logger.info("Client disconnected, stopping generation (user %s)", user_id)
                    return
                token = await run_in_threadpool(next, tokens, None)
                if token is None:
                    break
                if token:
                    sent.append(token)
                    yield _ndjson({"type": "token", "content": token})
            state = "complete"
            yield _ndjson({"type": "done"})
        except Exception as e:
            logger.exception("Streaming generation failed")
            state, error = "error", f"Error while generating the answer: {str(e)}"
            yield _ndjson({"type": "error", "detail": error})
        finally:
            # Runs on normal end, on disconnect and on cancellation: stops the Ollama stream if still running
            engine.cancel_event.set()
            # Shielded, so the answer is saved (and the account unblocked) even when the request was cancelled
            with anyio.CancelScope(shield=True):
                await run_in_threadpool(_finish, db_pool, turn, "".join(sent), state, sources, error)

    return StreamingResponse(
        event_stream(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
