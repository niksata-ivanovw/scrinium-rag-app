from typing import List, Optional

from pydantic import BaseModel, Field, field_validator

from app.services.llm_models import MODEL_NAME_PATTERN


class SettingsResponse(BaseModel):
    top_k: int
    rerank_enabled: bool
    # False when the server runs without the reranker (RERANK_ENABLED=0): the switch then has no effect
    rerank_available: bool
    # Vector search and keyword search, fused (Reciprocal Rank Fusion), before the reranker
    hybrid_enabled: bool
    # Split a question that asks for several things and search each part on its own
    decompose_enabled: bool
    # Search a second time for a fact that the first search didn't find
    follow_up_enabled: bool
    # The prompt in use: the user's own, or the default
    system_prompt: str
    default_system_prompt: str
    answer_model: str = Field(description="The model in use: the user's choice or the server default")
    default_answer_model: str


class SettingsUpdate(BaseModel):
    """Only the fields that are present change."""
    top_k: Optional[int] = Field(default=None, ge=1, le=10)
    rerank_enabled: Optional[bool] = None
    hybrid_enabled: Optional[bool] = None
    decompose_enabled: Optional[bool] = None
    follow_up_enabled: Optional[bool] = None
    system_prompt: Optional[str] = Field(default=None, max_length=4000, description="Empty or the default prompt resets it")
    answer_model: Optional[str] = Field(default=None, description="An installed model; the default model's name resets it")

    @field_validator("answer_model")
    @classmethod
    def _valid_model_name(cls, name: Optional[str]) -> Optional[str]:
        if name is not None and not MODEL_NAME_PATTERN.match(name):
            raise ValueError("Not a valid model name.")
        return name


class ModelItem(BaseModel):
    name: str
    installed: bool
    size_bytes: Optional[int] = None


class ModelsResponse(BaseModel):
    ollama_online: bool
    default_model: str
    # installed models first, then the suggested ones that are not installed yet
    models: List[ModelItem]


class PullRequest(BaseModel):
    name: str = Field(..., max_length=100)

    @field_validator("name")
    @classmethod
    def _valid_model_name(cls, name: str) -> str:
        name = name.strip()
        if not MODEL_NAME_PATTERN.match(name):
            raise ValueError("Not a valid model name.")
        return name
