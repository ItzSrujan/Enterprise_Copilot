
from collections.abc import Sequence
from langchain_core.documents import Document

from backend.app.rag.config import rag_config
from backend.app.rag.retrieval.hybrid import HybridRetriever
from backend.app.rag.retrieval.filters import filter_documents
from backend.app.rag.retrieval.fusion import reciprocal_rank_fusion
from backend.app.rag.reranking.cross_encoder import CrossEncoderReranker
from backend.app.rag.query.processor import process_query
from backend.app.core.config import settings
from backend.app.rag.guardrails.relevance import filter_relevant_documents
from backend.app.rag.retrieval.tickets import TicketRetriever
import time

from backend.app.observability.metrics import record_metric
from backend.app.observability.cost_tracker import get_active_request_id
from backend.app.observability.tracing import trace_rag_component

class DocRetriever:
    def __init__(self, data_path: str = "data/documents"):
        self.hybrid_retriever = HybridRetriever(data_path)
        self.reranker = CrossEncoderReranker()
        self.ticket_retriever = TicketRetriever()

    @trace_rag_component(name="Retrieval", run_type="retriever")
    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        candidate_k: int | None = None,
        doc_type: str | None = None,
        file_name: str | None = None,
        expanded_queries: Sequence[str] | None = None,
    ) -> list[Document]:
        effective_top_k = top_k if top_k is not None else rag_config.retrieval_top_k
        effective_candidate_k = candidate_k if candidate_k is not None else rag_config.vector_candidate_k

        if not query.strip() or effective_top_k <= 0 or effective_candidate_k <= 0:
            return []

        queries = [q for q in (expanded_queries or [query]) if isinstance(q, str) and q.strip()]
        if not queries:
            queries = [query]

        # Step 1: Retrieve PDF/document candidates using metadata-aware hybrid search.
        if len(queries) > 1 and hasattr(self.hybrid_retriever, "search_multi"):
            doc_candidates = self.hybrid_retriever.search_multi(
                queries=queries,
                k=effective_candidate_k,
                candidate_k=effective_candidate_k,
                doc_type=doc_type,
                file_name=file_name,
            )
        else:
            try:
                doc_candidates = self.hybrid_retriever.search(
                    query=queries[0],
                    k=effective_candidate_k,
                    candidate_k=effective_candidate_k,
                    doc_type=doc_type,
                    file_name=file_name,
                )
            except TypeError:
                # Backward compatibility for mock HybridRetrievers without filter kwargs
                doc_candidates = self.hybrid_retriever.search(
                    query=queries[0],
                    k=effective_candidate_k,
                    candidate_k=effective_candidate_k,
                )

        # Step 2: Retrieve support-ticket candidates if enabled.
        ticket_candidates: list[Document] = []
        if rag_config.enable_ticket_retrieval and self.ticket_retriever is not None:
            ticket_k = min(effective_candidate_k, rag_config.ticket_candidate_k)
            ticket_candidates = self.ticket_retriever.search(
                query=queries[0],
                k=ticket_k,
            )

        # Step 3: Deduplicate and combine document and ticket candidates via RRF.
        if doc_candidates and ticket_candidates:
            candidates = reciprocal_rank_fusion(
                [doc_candidates, ticket_candidates],
                k=rag_config.rrf_k,
                weights=[1.0, rag_config.rrf_ticket_weight],
            )
        else:
            candidates = doc_candidates or ticket_candidates

        # Step 4: Apply metadata filters (ensures ticket/mock candidates also respect filters).
        candidates = filter_documents(
            candidates,
            doc_type=doc_type,
            file_name=file_name,
        )

        if not candidates:
            return []

        # Step 5: Rerank all candidates by relevance to the primary query.
        if rag_config.enable_reranking:
            ranked_docs = self.reranker.rerank(
                query=query,
                documents=candidates,
                top_n=len(candidates),
            )
        else:
            ranked_docs = candidates

        # Step 6: Remove documents below the configured relevance threshold.
        min_score = (
            settings.reranker_min_score
            if settings.reranker_min_score is not None
            else rag_config.reranker_min_score
        )

        if min_score is not None and rag_config.enable_reranking:
            ranked_docs = filter_relevant_documents(
                documents=ranked_docs,
                min_score=min_score,
                min_keep=rag_config.min_relevant_docs,
                soft_floor=rag_config.reranker_soft_floor,
            )

        # Step 7: Return only the highest-ranked relevant documents.
        return ranked_docs[:effective_top_k]

    def search_with_query_processing(
        self,
        query: str,
        conversation_history: list[dict[str, str]] | None = None,
        top_k: int = 5,
        candidate_k: int = 20,
        document_type: str | None = None,
        file_name: str | None = None,
    ) -> dict:
        """Process a query, retrieve relevant documents, and return both."""

        start_time = time.perf_counter()

        try:
            if not query or not query.strip():
                raise ValueError("Query must not be empty.")

            if top_k <= 0 or candidate_k <= 0:
                raise ValueError("top_k and candidate_k must be positive.")

            query_result = process_query(
                query=query,
                conversation_history=conversation_history,
            )

            processed_query = query_result["rewritten_query"]
            expanded_queries = query_result.get("expanded_queries") or [processed_query]

            if len(expanded_queries) > 1:
                documents = self.retrieve(
                    query=processed_query,
                    top_k=top_k,
                    candidate_k=candidate_k,
                    doc_type=document_type,
                    file_name=file_name,
                    expanded_queries=expanded_queries,
                )
            else:
                documents = self.retrieve(
                    query=processed_query,
                    top_k=top_k,
                    candidate_k=candidate_k,
                    doc_type=document_type,
                    file_name=file_name,
                )

            return {
                "original_query": query_result["original_query"],
                "processed_query": processed_query,
                "category": query_result["category"],
                "documents": documents,
            }

        finally:
            latency = time.perf_counter() - start_time
            request_id = get_active_request_id()

            metadata = (
                {"request_id": request_id}
                if request_id
                else {}
            )

            record_metric(
                "retrieval_latency",
                round(latency, 6),
                "seconds",
                metadata,
            )