import logging
import threading
import weakref
from collections.abc import Callable

from langchain_core.documents import Document
from sqlalchemy.orm import Session

from backend.app.db.session import SessionLocal
from backend.app.observability.tracing import trace_rag_component
from backend.app.rag.retrieval.bm25 import BM25Retriever
from backend.app.rag.retrieval.fusion import reciprocal_rank_fusion
from backend.app.rag.retrieval.vector import load_persisted_chunks, similarity_search

logger = logging.getLogger(__name__)

_registry_lock = threading.Lock()
_active_retrievers: weakref.WeakSet["HybridRetriever"] = weakref.WeakSet()


def refresh_hybrid_retrievers() -> int:
    """
    Refresh all live PostgreSQL-backed HybridRetriever instances.
    Returns the number of retrievers refreshed.
    """
    with _registry_lock:
        retrievers = list(_active_retrievers)

    refreshed = 0
    for retriever in retrievers:
        if not retriever.uses_database_corpus:
            continue
        try:
            retriever.refresh()
            refreshed += 1
        except Exception as exc:
            logger.warning("Failed to refresh HybridRetriever BM25 index: %s", exc)
    return refreshed


class HybridRetriever:
    def __init__(
        self,
        data_path: str = "data/documents",
        session_factory: Callable[[], Session] = SessionLocal,
        documents: list[Document] | None = None,
    ):
        self.data_path = data_path
        self._session_factory = session_factory
        self._lock = threading.RLock()
        self.uses_database_corpus = documents is None

        if documents is not None:
            initial_docs = list(documents)
        else:
            initial_docs = load_persisted_chunks(self._session_factory)

        self.documents: list[Document] = initial_docs
        self.bm25_retriever = BM25Retriever(self.documents)

        with _registry_lock:
            _active_retrievers.add(self)

    def refresh(self) -> int:
        """
        Safely rebuild the BM25 index from PostgreSQL without exposing a partially
        rebuilt index or corrupting the existing index if database loading fails.
        """
        if not self.uses_database_corpus:
            return len(self.documents)

        new_documents = load_persisted_chunks(self._session_factory)
        new_bm25 = BM25Retriever(new_documents)

        with self._lock:
            self.documents = new_documents
            self.bm25_retriever = new_bm25

        logger.info("Refreshed HybridRetriever BM25 index with %d persisted chunks", len(new_documents))
        return len(new_documents)

    @trace_rag_component(name="Hybrid Retrieval", run_type="retriever")
    def search(
        self,
        query: str,
        k: int = 5,
        candidate_k: int = 20,
    ) -> list[Document]:
        vector_results = similarity_search(
            query=query,
            k=candidate_k,
        )

        with self._lock:
            bm25 = self.bm25_retriever

        bm25_results = bm25.search(
            query=query,
            k=candidate_k,
        )

        fused_results = reciprocal_rank_fusion(
            [vector_results, bm25_results]
        )

        return fused_results[:k]
