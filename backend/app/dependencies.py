from typing import Optional
import psycopg2.pool
from fastapi import Request
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.llms.ollama import Ollama

from app.services.guardrails import GuardrailConfig
from app.services.storage_service import MinioStorageService

DB_CONFIG = dict(
    dbname='rag_database',
    user='postgres',
    password='secret',
    host='127.0.0.1',
    port='5433'
)

class DatabasePool:
    def __init__(self):
        self.pool = psycopg2.pool.ThreadedConnectionPool(minconn=1, maxconn=10, **DB_CONFIG)

    def get_connection(self):
        conn = self.pool.getconn()
        return conn

    def release_connection(self, conn):
        self.pool.putconn(conn)

    def close_all(self):
        self.pool.closeall()

def get_db_pool(request: Request) -> DatabasePool:
    return request.app.state.db_pool

def get_embed_model(request: Request) -> BaseEmbedding:
    return request.app.state.embed_model

def get_llm_client(request: Request) -> Ollama:
    return request.app.state.llm_client

def get_reranker(request: Request):
    """The cross-encoder reranker, or None when RERANK_ENABLED=0."""
    return request.app.state.reranker

def get_guardrail_config(request: Request) -> GuardrailConfig:
    return request.app.state.guardrail_config

def get_quota_min_score(request: Request) -> Optional[float]:
    """The per-document quota's lowest reranker score (app/services/result_selection.py), None = no quota."""
    return request.app.state.quota_min_score

def get_follow_up_enabled(request: Request) -> bool:
    """Whether a missing fact is searched for a second time (app/services/follow_up_search.py)."""
    return request.app.state.follow_up_enabled

def get_storage_service(request: Request) -> MinioStorageService:
    return request.app.state.storage_service
