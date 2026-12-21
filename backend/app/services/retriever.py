from typing import List, Optional, Tuple

from llama_index.core.base.embeddings.base import BaseEmbedding
from pgvector.psycopg2 import register_vector

from app.dependencies import DatabasePool
from app.schemas.query import ChunkSource
from app.services.hybrid_search import keyword_query

# Rows are (id, content, cosine similarity, metadata[, keyword score])
VECTOR_SQL = """
    WITH candidates AS MATERIALIZED (
        SELECT c.id, c.content, c.metadata, c.embedding
        FROM document_chunks c
        JOIN documents d ON d.id = c.document_id
        WHERE d.user_id = %(user_id)s
          AND (%(ids)s::bigint[] IS NULL OR d.id = ANY(%(ids)s::bigint[]))
    )
    SELECT id, content, 1 - (embedding <=> %(vec)s::vector) AS similarity_score, metadata
    FROM candidates
    ORDER BY embedding <=> %(vec)s::vector
    LIMIT %(top_k)s;
"""

# Full-text search over content_tsv (GIN index). The column holds stems, and stemmed_tsquery stems the question's
# words the same way (migration 0008). ts_rank_cd normalization 1 divides by
# 1 + log(length), so long chunks don't win only because they contain more words.
# The cosine similarity is computed too, so every result shows the same kind of score in the app.
KEYWORD_SQL = """
    SELECT c.id, c.content, 1 - (c.embedding <=> %(vec)s::vector) AS similarity_score, c.metadata,
           ts_rank_cd(c.content_tsv, q, 1) AS keyword_score
    FROM document_chunks c
    JOIN documents d ON d.id = c.document_id
    CROSS JOIN stemmed_tsquery(%(query)s) AS q
    WHERE d.user_id = %(user_id)s
      AND (%(ids)s::bigint[] IS NULL OR d.id = ANY(%(ids)s::bigint[]))
      AND c.content_tsv @@ q
    ORDER BY keyword_score DESC, c.id
    LIMIT %(top_k)s;
"""

# The chunks at given positions: (document id, chunk_index) pairs, only in `user_id`'s documents
CHUNKS_AT_SQL = """
    SELECT c.id, c.content, 0.0 AS similarity_score, c.metadata
    FROM document_chunks c
    JOIN documents d ON d.id = c.document_id
    JOIN unnest(%(docs)s::bigint[], %(indexes)s::int[]) AS wanted(doc, idx)
      ON c.document_id = wanted.doc AND (c.metadata->>'chunk_index')::int = wanted.idx
    WHERE d.user_id = %(user_id)s;
"""


def _to_source(row) -> ChunkSource:
    chunk_id, content, score, meta = row[0], row[1].strip(), float(row[2]), row[3] or {}
    if len(row) > 4:
        meta = {**meta, "keyword_score": round(float(row[4]), 6)}
    return ChunkSource(
        content=content,
        similarity_score=score,
        file_name=meta.get("file_name"),
        page=meta.get("page"),
        chunk_index=meta.get("chunk_index"),
        section=meta.get("section"),
        metadata=meta,
        chunk_id=chunk_id,
    )


class VectorRetrieverService:
    def __init__(self, db_pool: DatabasePool, embed_model: BaseEmbedding):
        self.db_pool = db_pool
        self.embed_model = embed_model

    def _query_vector(self, query_text: str):
        # get_query_embedding, not get_text_embedding: questions and passages are embedded differently
        return self.embed_model.get_query_embedding(query_text)

    def _run(self, sql: str, params: dict) -> List[ChunkSource]:
        conn = self.db_pool.get_connection()
        try:
            register_vector(conn)
            with conn.cursor() as cur:
                cur.execute(sql, params)
                return [_to_source(row) for row in cur.fetchall()]
        finally:
            self.db_pool.release_connection(conn)

    def search(
        self,
        query_text: str,
        user_id: int,
        top_k: int = 3,
        document_ids: Optional[List[int]] = None,
        query_vector=None,
    ) -> List[ChunkSource]:
        """
        Vector search over the chunks of `user_id`'s documents only.
        document_ids narrows it to some of those documents; None or [] searches all of them.
        Ids of documents that belong to someone else simply match nothing.
        """
        # MATERIALIZED makes this an exact search over the user's chunks. Through the HNSW index,
        # Postgres would take the ~40 nearest chunks of ALL users and filter afterwards
        # (pgvector < 0.8 has no iterative scans), so a user with a small share of the data
        # would get fewer than top_k results, or none.
        vec = query_vector if query_vector is not None else self._query_vector(query_text)
        return self._run(VECTOR_SQL, {
            "user_id": user_id,
            "ids": list(document_ids) if document_ids else None,
            "vec": vec,
            "top_k": top_k,
        })

    def keyword_search(
        self,
        query_text: str,
        user_id: int,
        top_k: int = 20,
        document_ids: Optional[List[int]] = None,
        query_vector=None,
    ) -> List[ChunkSource]:
        """
        Full-text search over the same chunks as search(): chunks that contain any content word of the question
        (in any form the stemmer recognises),
        best ts_rank_cd first (score in metadata["keyword_score"]). Empty if the question has no content words.
        """
        query = keyword_query(query_text)
        if query is None:
            return []
        vec = query_vector if query_vector is not None else self._query_vector(query_text)
        return self._run(KEYWORD_SQL, {
            "user_id": user_id,
            "ids": list(document_ids) if document_ids else None,
            "vec": vec,
            "query": query,
            "top_k": top_k,
        })

    def chunks_at(self, user_id: int, positions) -> List[ChunkSource]:
        """The chunks at these (document id, chunk_index) positions, in any order; positions that don't exist are skipped."""
        if not positions:
            return []
        return self._run(CHUNKS_AT_SQL, {
            "user_id": user_id,
            "docs": [doc for doc, _ in positions],
            "indexes": [index for _, index in positions],
        })

    def hybrid_search(
        self,
        query_text: str,
        user_id: int,
        top_k: int = 20,
        document_ids: Optional[List[int]] = None,
    ) -> Tuple[List[ChunkSource], List[ChunkSource]]:
        """Both searches with `top_k` results each, sharing one question embedding: (vector hits, keyword hits)."""
        vec = self._query_vector(query_text)
        return (
            self.search(query_text, user_id, top_k, document_ids, query_vector=vec),
            self.keyword_search(query_text, user_id, top_k, document_ids, query_vector=vec),
        )
