import logging
import threading
from typing import Generator, List, Optional, Sequence

from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.base.response.schema import StreamingResponse
from llama_index.core.chat_engine import CondensePlusContextChatEngine
from llama_index.core.chat_engine.condense_plus_context import DEFAULT_CONDENSE_PROMPT_TEMPLATE
from llama_index.core.base.llms.generic_utils import messages_to_history_str
from llama_index.core.llms import LLM, ChatMessage, MessageRole
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.prompts import PromptTemplate
from llama_index.core.schema import MetadataMode, NodeWithScore, QueryBundle, TextNode
from llama_index.core.utils import get_tokenizer

from app.schemas.query import ChunkSource
from app.services.follow_up_search import FOLLOW_UP_KEY, add_follow_up, follow_up_query, has_clear_match
from app.services.hybrid_search import HYBRID_CANDIDATES, RRF_K, rrf_fuse
from app.services.neighbours import add_neighbours
from app.services.query_decomposition import MAX_MERGED_CHUNKS, decompose, merge_results, parts_instruction
from app.services.reranker import RERANK_CANDIDATES, Reranker
from app.services.retriever import VectorRetrieverService

logger = logging.getLogger("rag.chat")

SYSTEM_PROMPT = (
    "You are a precise assistant. Answer the user's question SOLELY based on the provided context. "
    "If the context supports only part of the answer, give that part and say explicitly which part is missing. "
    "Only if it supports no part of the answer, state that the information is missing. "
    "Answer in the language of the user's question."
)

# Also the beginning of the prompt that checks what is missing (follow_up_search.py)
CONTEXT_HEADER = """Here are the relevant excerpts from the documents the user selected for this search:

{context_str}"""

CONTEXT_PROMPT = CONTEXT_HEADER + """

Instruction: Answer the user's latest question using ONLY facts stated in the excerpts above.
Use the earlier conversation only to understand what the question refers to, never as a source of facts.
If the question asks for several things, check each one separately and answer every part the excerpts support.
A part is supported even if the excerpts word it differently, state it only briefly (in a list, a heading or
brackets) or give it without details: then answer it plainly with what they say.
Only if the excerpts say nothing about a part, say explicitly that this part is not present in the selected
documents. Never call a part missing and then give it, never withhold a supported part because another one is
missing, and never fill in a missing part yourself.
If the excerpts support no part of the answer, say that the answer is not present in the selected documents.
All this also holds for anything that was discussed earlier in the conversation."""

# Added to CONTEXT_PROMPT when the answer cites its sources. The app shows each number as a link to that excerpt.
CITATION_INSTRUCTION = """
Each excerpt begins with its number in square brackets. After each sentence or list item that uses an excerpt,
write that excerpt's number in square brackets, for example [2] or [1][3]. Cite only excerpts that state what the
sentence says. Do not cite anything for a part that is missing, and do not list the sources at the end."""


def number_excerpts(nodes: Sequence[NodeWithScore]) -> None:
    """Puts [1], [2], ... before each excerpt as the LLM sees it, in the order of `nodes` (and of the app's sources)."""
    for number, node in enumerate(nodes, start=1):
        node.node.text_template = f"[{number}]\n{{metadata_str}}\n\n{{content}}"


def system_prompt_for(custom_prompt: str = "") -> str:
    """The user's own system prompt (Settings), or SYSTEM_PROMPT when they have none.
    CONTEXT_PROMPT, which tells the model to use only the retrieved excerpts, is separate and not editable."""
    return (custom_prompt or "").strip() or SYSTEM_PROMPT


# Key in ChatMessage.additional_kwargs that records which documents a turn was answered from
SCOPE_KEY = "rag_scope"


def scope_of(document_ids: Optional[Sequence[int]]) -> Optional[List[int]]:
    """Canonical scope: None = all documents, otherwise a sorted list of document ids."""
    return sorted(set(document_ids)) if document_ids else None


def scope_covers(current: Optional[List[int]], earlier: Optional[List[int]]) -> bool:
    """True if everything an earlier turn could see is still searchable in the current scope."""
    if current is None:
        return True
    if earlier is None:
        return False
    return set(earlier) <= set(current)


def filter_history_by_scope(history: List[ChatMessage], scope: Optional[List[int]]) -> List[ChatMessage]:
    """
    Drops question/answer turns that were answered from documents outside the current scope,
    so the LLM can't repeat facts from a document the user has since deselected.
    Messages without a recorded scope (older sessions) are treated as "all documents".
    """
    kept: List[ChatMessage] = []
    for msg in history:
        if msg.role == MessageRole.ASSISTANT and not scope_covers(scope, msg.additional_kwargs.get(SCOPE_KEY)):
            if kept and kept[-1].role == MessageRole.USER:
                kept.pop()  # drop the question that belongs to this answer as well
            continue
        kept.append(msg)
    return kept


# The reranker chooses from at least this many candidates per chunk it keeps, so it always has something to
# filter out: with top_k 4 it scores 8 chunks (RERANK_CANDIDATES), with top_k 10 it scores 20.
CANDIDATES_PER_RESULT = 2


def rerank_candidates(top_k: int, minimum: int = RERANK_CANDIDATES) -> int:
    """How many chunks go to the reranker to keep `top_k`: `minimum`, or 2 x top_k if that is more."""
    return max(minimum, CANDIDATES_PER_RESULT * top_k)


class PgVectorRetriever(BaseRetriever):
    """
    Adapts VectorRetrieverService (pgvector search) to the LlamaIndex retriever interface.
    With a reranker, the search fetches rerank_candidates(top_k) chunks and the reranker keeps the best `top_k`;
    without one, the search returns `top_k` chunks directly.
    """

    def __init__(
        self,
        service: VectorRetrieverService,
        user_id: int,
        top_k: int = 3,
        document_ids: Optional[List[int]] = None,
        reranker: Optional[Reranker] = None,
        candidates: int = RERANK_CANDIDATES,
    ):
        super().__init__()
        self._service = service
        self._user_id = user_id
        self._top_k = top_k
        self._document_ids = document_ids
        self._reranker = reranker
        self._candidates = rerank_candidates(top_k, candidates)

    def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        sources = self._service.search(
            query_bundle.query_str,
            user_id=self._user_id,
            top_k=self._candidates if self._reranker else self._top_k,
            document_ids=self._document_ids,
        )
        if self._reranker:
            sources = self._reranker.rerank(query_bundle.query_str, sources, self._top_k)
        return sources_to_nodes(sources)

    def chunks_at(self, positions) -> List[NodeWithScore]:
        """The chunks at (document id, chunk_index) positions, for app/services/neighbours.py."""
        return sources_to_nodes(self._service.chunks_at(self._user_id, positions))


# Scores that hybrid search adds to a chunk's metadata: shown in the app, but not given to the LLM
_HYBRID_SCORE_KEYS = ["rrf_score", "keyword_score"]


def sources_to_nodes(sources: List[ChunkSource]) -> List[NodeWithScore]:
    return [
        NodeWithScore(
            node=TextNode(text=s.content, metadata=s.metadata, excluded_llm_metadata_keys=list(_HYBRID_SCORE_KEYS)),
            score=s.similarity_score,
        )
        for s in sources
    ]


class HybridRetriever(BaseRetriever):
    """
    Hybrid search, with the same interface as PgVectorRetriever:
      1. the vector search and the keyword search each return `per_search` chunks (default 20),
      2. Reciprocal Rank Fusion merges the two lists (app/services/hybrid_search.py),
      3. with a reranker, the best rerank_candidates(top_k) fused chunks (8, or 2 x top_k if more) are reranked
         and the best `top_k` kept;
         without one, the best `top_k` fused chunks are used directly.
    Each chunk keeps its cosine similarity in similarity_score; metadata gets "rrf_score",
    "keyword_score" (if the keyword search found it) and "rerank_score" (if reranked).
    """

    def __init__(
        self,
        service: VectorRetrieverService,
        user_id: int,
        top_k: int = 3,
        document_ids: Optional[List[int]] = None,
        reranker: Optional[Reranker] = None,
        candidates: int = RERANK_CANDIDATES,
        per_search: int = HYBRID_CANDIDATES,
        rrf_k: int = RRF_K,
    ):
        super().__init__()
        self._service = service
        self._user_id = user_id
        self._top_k = top_k
        self._document_ids = document_ids
        self._reranker = reranker
        self._candidates = rerank_candidates(top_k, candidates)
        self._per_search = max(per_search, self._candidates)
        self._rrf_k = rrf_k

    def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        question = query_bundle.query_str
        vector_hits, keyword_hits = self._service.hybrid_search(
            question, user_id=self._user_id, top_k=self._per_search, document_ids=self._document_ids,
        )
        fused = rrf_fuse([vector_hits, keyword_hits], k=self._rrf_k)
        if self._reranker:
            sources = self._reranker.rerank(question, fused[: self._candidates], self._top_k)
        else:
            sources = fused[: self._top_k]
        return sources_to_nodes(sources)

    def chunks_at(self, positions) -> List[NodeWithScore]:
        """The chunks at (document id, chunk_index) positions, for app/services/neighbours.py."""
        return sources_to_nodes(self._service.chunks_at(self._user_id, positions))


def node_to_source(node: NodeWithScore) -> ChunkSource:
    meta = node.node.metadata or {}
    return ChunkSource(
        content=node.node.get_content(),
        similarity_score=float(node.score or 0.0),
        file_name=meta.get("file_name"),
        page=meta.get("page"),
        chunk_index=meta.get("chunk_index"),
        section=meta.get("section"),
        metadata=meta,
    )


def cancellable(tokens: Generator[str, None, None], cancel: threading.Event) -> Generator[str, None, None]:
    """
    Stops pulling tokens from the LLM once `cancel` is set, and closes the LLM stream,
    which closes the HTTP connection to Ollama so it stops generating.
    """
    try:
        for token in tokens:
            if cancel.is_set():
                break
            yield token
    finally:
        tokens.close()


# Room kept free for the answer in the model's context window
ANSWER_TOKENS = 1024


def count_tokens(text: str) -> int:
    """LlamaIndex's own count. For Bulgarian it is about a third higher than qwen's, so it errs on the safe side."""
    return len(get_tokenizer()(text))


def context_text(nodes: Sequence[NodeWithScore]) -> str:
    """The excerpts as the answer prompt shows them."""
    return "\n\n".join(node.node.get_content(MetadataMode.LLM) for node in nodes)


def fit_to_budget(nodes: List[NodeWithScore], budget: int) -> List[NodeWithScore]:
    """
    Leaves out chunks until the rest fit in `budget` tokens, weakest first: from the end of the list, but before
    the chunks of the second search, if there are any. At least one chunk stays. Without this, Ollama
    would cut the beginning of a prompt that is too long, or LlamaIndex would split it over several LLM calls.
    """
    kept = list(nodes)
    second = sum(FOLLOW_UP_KEY in n.node.metadata for n in kept)
    while len(kept) > 1 and count_tokens(context_text(kept)) > budget:
        first = len(kept) - second
        if first > 1:
            kept.pop(first - 1)
        else:
            kept.pop()
            second = max(0, second - 1)
    if len(kept) < len(nodes):
        logger.info("%d of %d excerpts fit in the context window", len(kept), len(nodes))
    return kept


class RAGChatEngine(CondensePlusContextChatEngine):
    """
    CondensePlusContextChatEngine that can rewrite follow-up questions with a separate LLM, and split a
    question that asks for several things into sub-questions that are searched one by one. After the search it
    can run one more for a fact that is still missing.

    Rewriting a follow-up into a standalone question is a small task; running it on a
    reasoning ("thinking") model makes it take tens of seconds and can hit the request timeout.
    """

    condense_llm: Optional[LLM] = None
    # Splits questions into sub-questions (app/services/query_decomposition.py); None = search the question as it is
    decompose_llm: Optional[LLM] = None
    # Writes the query of the second search (app/services/follow_up_search.py); None = search once
    follow_up_llm: Optional[LLM] = None
    # Add the chunks before and after the best results (app/services/neighbours.py)
    neighbours: bool = False
    # Number the excerpts and tell the LLM to cite them, as [1], [2], ...
    cite_sources: bool = False
    scope: Optional[List[int]] = None
    # Set it to stop a running stream_chat (e.g. the client disconnected)
    cancel_event: Optional[threading.Event] = None

    def _condense_question(self, chat_history: List[ChatMessage], latest_message: str) -> str:
        if self.condense_llm is None or self._skip_condense or not chat_history:
            return super()._condense_question(chat_history, latest_message)
        prompt = DEFAULT_CONDENSE_PROMPT_TEMPLATE.format(
            chat_history=messages_to_history_str(chat_history),
            question=latest_message,
        )
        return self.condense_llm.complete(prompt).text.strip() or latest_message

    def _get_nodes(self, message: str) -> List[NodeWithScore]:
        # `message` is the standalone question: a follow-up was already rewritten
        parts = decompose(message, self.decompose_llm) if self.decompose_llm else [message]
        # Runs before the answer prompt is built, so the LLM also sees the parts it has to cover
        citations = CITATION_INSTRUCTION if self.cite_sources else ""
        self._context_prompt_template = PromptTemplate(CONTEXT_PROMPT + citations + parts_instruction(parts))
        if len(parts) == 1:
            nodes = super()._get_nodes(message)
            clear = has_clear_match(nodes)
        else:
            # The whole question is searched too: a sub-question can lose a detail that the search needs
            whole, *per_part = [super(RAGChatEngine, self)._get_nodes(query) for query in [message, *parts]]
            clear = all(has_clear_match(found) for found in per_part)  # before merging, which mixes the scores
            nodes = merge_results(parts, per_part, whole)
        if self.neighbours and hasattr(self._retriever, "chunks_at"):
            nodes = add_neighbours(nodes, self._retriever.chunks_at)[:MAX_MERGED_CHUNKS]
        budget = self._context_budget(message)
        nodes = self._numbered(fit_to_budget(nodes, budget))
        if self.follow_up_llm and nodes and not clear:
            query = follow_up_query(
                message, CONTEXT_HEADER.format(context_str=context_text(nodes)), [message, *parts], self.follow_up_llm
            )
            if query:
                found = super()._get_nodes(query)
                nodes = self._numbered(fit_to_budget(add_follow_up(nodes, found, query), budget))
        return nodes

    def _numbered(self, nodes: List[NodeWithScore]) -> List[NodeWithScore]:
        # Numbered before the check for a missing fact too, so its prompt begins like the answer's (Ollama's cache)
        if self.cite_sources:
            number_excerpts(nodes)
        return nodes

    def _context_budget(self, message: str) -> int:
        """Tokens left for the excerpts after the instructions, the conversation, the question and the answer."""
        history = "\n".join(str(m.content) for m in self._memory.get(input=message))
        other = count_tokens("\n".join([self._context_prompt_template.template, self._system_prompt, history, message]))
        return self._llm.metadata.context_window - ANSWER_TOKENS - other

    def _get_response_synthesizer(self, chat_history: List[ChatMessage], streaming: bool = False):
        # The full history is still used above to rewrite follow-ups into standalone questions;
        # only the answer step is restricted to turns from the current scope.
        synthesizer = super()._get_response_synthesizer(filter_history_by_scope(chat_history, self.scope), streaming)
        if streaming and self.cancel_event is not None:
            # LlamaIndex consumes the LLM stream in its own thread, to the very end, even if nobody reads it.
            # Wrapping the token generator here lets cancel_event stop that thread and the Ollama request.
            cancel = self.cancel_event
            synthesize = synthesizer.synthesize

            def synthesize_cancellable(*args, **kwargs):
                response = synthesize(*args, **kwargs)
                if isinstance(response, StreamingResponse) and response.response_gen is not None:
                    response.response_gen = cancellable(response.response_gen, cancel)
                return response

            synthesizer.synthesize = synthesize_cancellable
        return synthesizer


# Token budget for earlier conversation given to the LLM; older messages are left out
HISTORY_TOKEN_LIMIT = 3000


def build_chat_engine(
    retriever: BaseRetriever,
    llm: LLM,
    history: List[ChatMessage],
    condense_llm: Optional[LLM] = None,
    decompose_llm: Optional[LLM] = None,
    follow_up_llm: Optional[LLM] = None,
    neighbours: bool = False,
    cite_sources: bool = False,
    document_ids: Optional[Sequence[int]] = None,
    system_prompt: str = "",
) -> RAGChatEngine:
    """
    `history` is the user's stored conversation (oldest first), each message tagged with its document scope.
    The engine's memory is built from it for this one request; saving the new turn is up to the caller.
    """
    scope = scope_of(document_ids)
    engine = RAGChatEngine.from_defaults(
        retriever=retriever,
        llm=llm,
        memory=ChatMemoryBuffer.from_defaults(chat_history=history, token_limit=HISTORY_TOKEN_LIMIT),
        system_prompt=system_prompt_for(system_prompt),
        context_prompt=CONTEXT_PROMPT,
    )
    engine.condense_llm = condense_llm
    engine.decompose_llm = decompose_llm
    engine.follow_up_llm = follow_up_llm
    engine.neighbours = neighbours
    engine.cite_sources = cite_sources
    engine.scope = scope
    engine.cancel_event = threading.Event()
    return engine
