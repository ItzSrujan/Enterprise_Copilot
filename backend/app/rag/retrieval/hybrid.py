import logging
import threading
import weakref
from collections.abc import Callable, Sequence

from langchain_core.documents import Document
from sqlalchemy.orm import Session

from backend.app.db.session import SessionLocal
from backend.app.observability.tracing import trace_rag_component
from backend.app.rag.config import rag_config
from backend.app.rag.embeddings.factory import get_embeddings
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
        candidate_k: int | None = None,
        doc_type: str | None = None,
        file_name: str | None = None,
        query_vector: list[float] | None = None,
        diagnostics: dict | None = None,
        rrf_top_n: int | None = None,
    ) -> list[Document]:
        effective_rrf_k = rrf_top_n if rrf_top_n is not None else k
        if not query or not query.strip() or effective_rrf_k <= 0:
            if diagnostics is not None:
                diagnostics["vector_results"] = []
                diagnostics["bm25_results"] = []
                diagnostics["rrf_results"] = []
                diagnostics["rrf_dropped_chunk_ids"] = []
            return []

        vec_k = candidate_k if candidate_k is not None else rag_config.vector_candidate_k
        bm25_k = candidate_k if candidate_k is not None else rag_config.bm25_candidate_k

        result_lists: list[list[Document]] = []
        weights: list[float] = []
        vector_results: list[Document] = []
        bm25_results: list[Document] = []

        if rag_config.enable_vector_search:
            vector_results = similarity_search(
                query=query,
                k=vec_k,
                doc_type=doc_type,
                file_name=file_name,
                query_vector=query_vector,
                session_factory=self._session_factory,
            )
            result_lists.append(vector_results)
            weights.append(rag_config.rrf_vector_weight)

        if rag_config.enable_bm25:
            with self._lock:
                bm25 = self.bm25_retriever
            bm25_results = bm25.search(
                query=query,
                k=bm25_k,
                doc_type=doc_type,
                file_name=file_name,
            )
            result_lists.append(bm25_results)
            weights.append(rag_config.rrf_bm25_weight)

        if not result_lists:
            if diagnostics is not None:
                diagnostics["vector_results"] = []
                diagnostics["bm25_results"] = []
                diagnostics["rrf_results"] = []
                diagnostics["rrf_dropped_chunk_ids"] = []
            return []

        fused_results = reciprocal_rank_fusion(
            result_lists,
            k=rag_config.rrf_k,
            weights=weights,
        )

        if diagnostics is not None:
            diagnostics["vector_results"] = [
                {
                    "chunk_id": (d.metadata or {}).get("chunk_id"),
                    "rank": rank,
                    "vector_score": (d.metadata or {}).get("vector_score"),
                    "file_name": (d.metadata or {}).get("file_name"),
                    "document_type": (d.metadata or {}).get("document_type"),
                    "page": (d.metadata or {}).get("page"),
                }
                for rank, d in enumerate(vector_results, start=1)
            ]
            diagnostics["bm25_results"] = [
                {
                    "chunk_id": (d.metadata or {}).get("chunk_id"),
                    "rank": rank,
                    "bm25_score": (d.metadata or {}).get("bm25_score"),
                    "file_name": (d.metadata or {}).get("file_name"),
                    "document_type": (d.metadata or {}).get("document_type"),
                    "page": (d.metadata or {}).get("page"),
                }
                for rank, d in enumerate(bm25_results, start=1)
            ]
            all_rrf = [
                {
                    "chunk_id": (d.metadata or {}).get("chunk_id"),
                    "rank": rank,
                    "rrf_score": (d.metadata or {}).get("rrf_score"),
                    "file_name": (d.metadata or {}).get("file_name"),
                    "document_type": (d.metadata or {}).get("document_type"),
                    "page": (d.metadata or {}).get("page"),
                }
                for rank, d in enumerate(fused_results, start=1)
            ]
            diagnostics["rrf_results"] = all_rrf[:effective_rrf_k]
            diagnostics["rrf_dropped_chunk_ids"] = [
                item["chunk_id"] for item in all_rrf[effective_rrf_k:]
            ]

        return fused_results[:effective_rrf_k]

    def search_multi(
        self,
        queries: Sequence[str],
        k: int = 5,
        candidate_k: int | None = None,
        doc_type: str | None = None,
        file_name: str | None = None,
    ) -> list[Document]:
        """Run hybrid retrieval across multiple query variants and fuse with RRF."""
        cleaned = [q.strip() for q in queries if isinstance(q, str) and q.strip()]
        if not cleaned or k <= 0:
            return []
        if len(cleaned) == 1:
            return self.search(
                query=cleaned[0],
                k=k,
                candidate_k=candidate_k,
                doc_type=doc_type,
                file_name=file_name,
            )

        query_vectors: list[list[float] | None] = [None] * len(cleaned)
        if rag_config.enable_vector_search:
            query_vectors = list(get_embeddings().embed_documents(cleaned))

        per_query_lists = [
            self.search(
                query=q,
                k=candidate_k or rag_config.vector_candidate_k,
                candidate_k=candidate_k,
                doc_type=doc_type,
                file_name=file_name,
                query_vector=q_vec,
            )
            for q, q_vec in zip(cleaned, query_vectors)
        ]
        # Give primary query full weight and secondary sub-queries slightly lower weight
        weights = [1.0] + [0.8] * (len(per_query_lists) - 1)
        fused = reciprocal_rank_fusion(
            per_query_lists,
            k=rag_config.rrf_k,
            weights=weights,
        )
        return fused[:k]
