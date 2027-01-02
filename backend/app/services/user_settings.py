"""Per-user settings (table `user_settings`). A user who never saved anything gets the defaults."""
from dataclasses import dataclass, replace
from typing import Optional

from app.dependencies import DatabasePool

DEFAULT_TOP_K = 4


@dataclass
class UserSettings:
    top_k: int = DEFAULT_TOP_K
    rerank_enabled: bool = True
    system_prompt: str = ""  # "" = the default prompt (chat_service.SYSTEM_PROMPT)
    answer_model: Optional[str] = None  # None = the server's default model
    hybrid_enabled: bool = False  # vector + keyword search fused with RRF (app/services/hybrid_search.py)
    decompose_enabled: bool = False  # split multi-part questions (app/services/query_decomposition.py)
    follow_up_enabled: bool = False  # search again for a missing fact (app/services/follow_up_search.py)


def get(db_pool: DatabasePool, user_id: int) -> UserSettings:
    conn = db_pool.get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT top_k, rerank_enabled, system_prompt, answer_model, hybrid_enabled, decompose_enabled,
                          follow_up_enabled
                   FROM user_settings WHERE user_id = %s""",
                (user_id,),
            )
            row = cur.fetchone()
            return UserSettings(*row) if row else UserSettings()
    finally:
        db_pool.release_connection(conn)


def save(db_pool: DatabasePool, user_id: int, settings: UserSettings) -> UserSettings:
    conn = db_pool.get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO user_settings (user_id, top_k, rerank_enabled, system_prompt, answer_model, hybrid_enabled,
                                           decompose_enabled, follow_up_enabled)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (user_id) DO UPDATE
                SET top_k = EXCLUDED.top_k, rerank_enabled = EXCLUDED.rerank_enabled,
                    system_prompt = EXCLUDED.system_prompt, answer_model = EXCLUDED.answer_model,
                    hybrid_enabled = EXCLUDED.hybrid_enabled, decompose_enabled = EXCLUDED.decompose_enabled,
                    follow_up_enabled = EXCLUDED.follow_up_enabled,
                    updated_at = now()
                """,
                (user_id, settings.top_k, settings.rerank_enabled, settings.system_prompt, settings.answer_model,
                 settings.hybrid_enabled, settings.decompose_enabled, settings.follow_up_enabled),
            )
        conn.commit()
        return settings
    except Exception:
        conn.rollback()
        raise
    finally:
        db_pool.release_connection(conn)


def update(db_pool: DatabasePool, user_id: int, **changes) -> UserSettings:
    """Changes only the given fields and keeps the rest."""
    return save(db_pool, user_id, replace(get(db_pool, user_id), **changes))
