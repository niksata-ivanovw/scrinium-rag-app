from datetime import datetime

from pydantic import BaseModel, Field, field_validator
from typing import Any, Dict, List, Literal, Optional

class ChunkSource(BaseModel):
    content: str
    similarity_score: float
    file_name: Optional[str] = None
    page: Optional[int] = None
    chunk_index: Optional[int] = None
    section: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    # document_chunks.id, so hybrid search can tell when both searches found the same chunk; not sent to clients
    chunk_id: Optional[int] = Field(default=None, exclude=True)

class QueryRequest(BaseModel):
    session_id: int = Field(..., description="Чатът, към който принадлежи въпросът (от POST /sessions или GET /sessions)")
    question: str = Field(..., min_length=2, example="Колко точки получава човекът на позиция 4?")
    top_k: Optional[int] = Field(
        default=None, ge=1, le=10,
        description="Брой откъси, които получава моделът (след преподреждането). Без стойност: от настройките на потребителя",
    )
    document_ids: Optional[List[int]] = Field(
        default=None,
        max_length=200,
        description="ID-та на документи (от GET /documents), в които да се търси. Празен списък или null = всички документи.",
    )
    regenerate: bool = Field(
        default=False,
        description="Генерира наново отговора на последния въпрос: предишният ход се маха от историята преди отговора",
    )

    language: Optional[Literal["bg", "en"]] = Field(
        default=None,
        description="Език на съобщението, когато въпросът не е по документите. Без стойност: според азбуката на въпроса",
    )

    @field_validator("document_ids")
    @classmethod
    def _normalize_document_ids(cls, ids: Optional[List[int]]) -> Optional[List[int]]:
        if ids is None:
            return None
        return list(dict.fromkeys(ids))  # drop duplicates, keep order

class ChatHistoryMessage(BaseModel):
    id: int
    role: str  # user | assistant
    content: str
    created_at: datetime
    document_ids: Optional[List[int]] = Field(default=None, description="Документите, в които е търсено; null = всички")
    target_files: List[str] = Field(default_factory=list, description="Имената им към момента на въпроса")
    sources: List[Dict[str, Any]] = Field(default_factory=list)
    status: str = Field(..., description="generating | complete | stopped | error")
    error: Optional[str] = None


class ChatHistoryResponse(BaseModel):
    messages: List[ChatHistoryMessage]


class ChatSessionItem(BaseModel):
    id: int
    title: str
    created_at: datetime
    updated_at: datetime
    document_ids: Optional[List[int]] = Field(default=None, description="Документите, в които търси чатът; null = всички")
    message_count: int = 0


class ChatSessionListResponse(BaseModel):
    sessions: List[ChatSessionItem]


class ChatSessionCreate(BaseModel):
    title: Optional[str] = Field(default=None, max_length=200, description="По избор; иначе чатът се кръщава по първия въпрос")
    document_ids: Optional[List[int]] = Field(default=None, max_length=200, description="Обхват на чата; null = всички документи")


class ChatSessionScope(BaseModel):
    document_ids: Optional[List[int]] = Field(default=None, max_length=200, description="null или празен списък = всички документи")


class ChatSessionRename(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)

    @field_validator("title")
    @classmethod
    def _not_blank(cls, title: str) -> str:
        if not title.strip():
            raise ValueError("title must not be blank")
        return title


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: List[ChunkSource]