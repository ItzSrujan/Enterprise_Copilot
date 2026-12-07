
from langchain_core.documents import Document

from backend.app.rag.retrieval.hybrid import HybridRetriever
from backend.app.rag.retrieval.filters import filter_documents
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
        top_k: int = 5,
        candidate_k: int = 20,
        doc_type: str | None = None,
        file_name: str | None = None,
    ) -> list[Document]:

        if not query.strip() or top_k <= 0 or candidate_k <= 0:
            return []

        # Step 1: Retrieve PDF/document candidates using hybrid search.
        candidates = self.hybrid_retriever.search(
            query=query,
            k=candidate_k,
            candidate_k=candidate_k,
        )

        # Step 2: Retrieve support-ticket candidates.
        ticket_candidates = self.ticket_retriever.search(
            query=query,
            k=candidate_k,
        )

        # Step 3: Combine document and ticket candidates.
        candidates.extend(ticket_candidates)

        # Step 4: Apply optional metadata filters.
        candidates = filter_documents(
            candidates,
            doc_type=doc_type,
            file_name=file_name,
        )

        if not candidates:
            return []

        # Step 5: Rerank all candidates by relevance to the query.
        ranked_docs = self.reranker.rerank(
            query=query,
            documents=candidates,
            top_n=len(candidates),
        )

        # Step 6: Remove documents below the configured relevance threshold.
        min_score = settings.reranker_min_score

        if min_score is not None:
            ranked_docs = filter_relevant_documents(
                documents=ranked_docs,
                min_score=min_score,
            )

        # Step 7: Return only the highest-ranked relevant documents.
        return ranked_docs[:top_k]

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