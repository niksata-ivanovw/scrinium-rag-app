import json
import logging
from typing import Iterator

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse

from app.dependencies import DatabasePool, get_db_pool
from app.schemas.settings import ModelItem, ModelsResponse, PullRequest, SettingsResponse, SettingsUpdate
from app.security import get_current_user_id
from app.services import llm_models, user_settings
from app.services.chat_service import SYSTEM_PROMPT

logger = logging.getLogger("rag.settings")

router = APIRouter(prefix="/settings", tags=["Settings"])


def _response(request: Request, s: user_settings.UserSettings) -> SettingsResponse:
    return SettingsResponse(
        top_k=s.top_k,
        rerank_enabled=s.rerank_enabled,
        rerank_available=request.app.state.reranker is not None,
        hybrid_enabled=s.hybrid_enabled,
        decompose_enabled=s.decompose_enabled,
        follow_up_enabled=s.follow_up_enabled,
        system_prompt=s.system_prompt or SYSTEM_PROMPT,
        default_system_prompt=SYSTEM_PROMPT,
        answer_model=s.answer_model or llm_models.DEFAULT_ANSWER_MODEL,
        default_answer_model=llm_models.DEFAULT_ANSWER_MODEL,
    )


@router.get("", response_model=SettingsResponse, summary="The current user's settings")
def get_settings(
        request: Request,
        user_id: int = Depends(get_current_user_id),
        db_pool: DatabasePool = Depends(get_db_pool),
):
    return _response(request, user_settings.get(db_pool, user_id))


@router.patch(
    "",
    response_model=SettingsResponse,
    summary="Change some of the current user's settings",
    responses={409: {"description": "The chosen answer model is not installed"}},
)
def update_settings(
        body: SettingsUpdate,
        request: Request,
        user_id: int = Depends(get_current_user_id),
        db_pool: DatabasePool = Depends(get_db_pool),
):
    changes = body.model_dump(exclude_none=True)

    if "answer_model" in changes:
        model = changes["answer_model"]
        if model == llm_models.DEFAULT_ANSWER_MODEL:
            changes["answer_model"] = None  # the default is stored as "no choice", so a new default applies to everyone
        else:
            try:
                installed = llm_models.is_installed(model)
            except llm_models.OllamaUnavailableError:
                raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Ollama is not reachable.")
            if not installed:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=f"The model '{model}' is not installed. Install it first.",
                )
    if "system_prompt" in changes:
        prompt = changes["system_prompt"].strip()
        changes["system_prompt"] = "" if prompt == SYSTEM_PROMPT else prompt  # the default is stored as "no choice"

    return _response(request, user_settings.update(db_pool, user_id, **changes))


@router.get("/models", response_model=ModelsResponse, summary="Installed and suggested answer models")
def list_models(_: int = Depends(get_current_user_id)):
    try:
        installed = llm_models.list_installed()
        online = True
    except llm_models.OllamaUnavailableError:
        installed, online = [], False

    names = {m.name for m in installed}
    models = [ModelItem(name=m.name, installed=True, size_bytes=m.size_bytes) for m in installed]
    for suggested in llm_models.SUGGESTED_MODELS:
        if suggested not in names and f"{suggested}:latest" not in names:
            models.append(ModelItem(name=suggested, installed=False))
    return ModelsResponse(ollama_online=online, default_model=llm_models.DEFAULT_ANSWER_MODEL, models=models)


@router.post(
    "/models/pull",
    summary="Install a model (download it into Ollama)",
    responses={200: {"description": "NDJSON: {status, total?, completed?} lines, ending with {status: success} or {error}"}},
)
def pull_model(body: PullRequest, _: int = Depends(get_current_user_id)):
    """
    Models are large (several GB) and are only downloaded here, when a user asks for it.
    Streams Ollama's progress as NDJSON. Any logged-in user can start a download on this machine.
    """
    logger.info("Installing model %s", body.name)

    def events() -> Iterator[str]:
        for event in llm_models.pull_stream(body.name):
            yield json.dumps(event, ensure_ascii=False) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
