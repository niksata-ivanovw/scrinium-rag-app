"""
reranker.py - reorders retrieved chunks with a cross-encoder (BAAI/bge-reranker-v2-m3).

The vector search compares a question vector with chunk vectors that were made without the question.
A cross-encoder reads the question and one chunk together, which ranks much better, but it is too slow
to run over every chunk. So the search fetches a few more candidates than the LLM gets (RERANK_CANDIDATES),
the reranker scores them, and only the best top_k go to the LLM.

The model runs inside the Python process (Hugging Face), like the embedding model. The first load
downloads about 2.3 GB. In half precision on a GPU it takes about 1.2 GB of memory. It reads at most
MAX_TOKENS of the question and chunk together.
"""
import threading

import torch
from sentence_transformers import CrossEncoder

from app.schemas.query import ChunkSource

RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
# How many chunks the vector search fetches for the reranker to choose from
RERANK_CANDIDATES = 12
MAX_TOKENS = 512

_lock = threading.Lock()  # one call at a time, as for the embedding model (app/services/embeddings.py)


def _device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Reranker:
    def __init__(self, model_name: str = RERANK_MODEL):
        device = _device()
        self.model_name = model_name
        self.model = CrossEncoder(
            model_name,
            max_length=MAX_TOKENS,
            device=device,
            model_kwargs={"dtype": torch.float16} if device != "cpu" else {},
        )

    def rerank(self, question: str, sources: list[ChunkSource], top_n: int) -> list[ChunkSource]:
        """The top_n best chunks for the question, best first. Each keeps its vector score in
        similarity_score and gets the reranker's score (0-1) in metadata["rerank_score"]."""
        if not sources:
            return []
        with _lock:
            scores = self.model.predict(
                [(question, s.content) for s in sources], batch_size=8
            )
        ranked = sorted(zip(sources, scores), key=lambda pair: float(pair[1]), reverse=True)[:top_n]
        out = []
        for source, score in ranked:
            source.metadata = {**source.metadata, "rerank_score": round(float(score), 4)}
            out.append(source)
        return out


def build_reranker() -> Reranker:
    return Reranker()
