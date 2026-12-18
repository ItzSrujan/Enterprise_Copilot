
import logging
from collections.abc import Sequence
from langchain_core.documents import Document

from backend.app.rag.config import rag_config
from backend.app.rag.retrieval.hybrid import HybridRetriever
from backend.app.rag.retrieval.filters import (
    adaptive_filter_documents,
    evidence_coverage_filter_documents,
    filter_documents,
    redundancy_filter_documents,
)
from backend.app.rag.retrieval.fusion import _document_key, reciprocal_rank_fusion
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
        diagnostics: dict | None = None,
        rrf_top_n: int | None = None,
    ) -> list[Document]:
        effective_top_k = top_k if top_k is not None else rag_config.retrieval_top_k
        if rag_config.max_returned_docs > 0:
            effective_top_k = min(effective_top_k, rag_config.max_returned_docs)
        effective_candidate_k = candidate_k if candidate_k is not None else rag_config.vector_candidate_k
        effective_rrf_top_n = rrf_top_n if rrf_top_n is not None else rag_config.rrf_top_n

        if not query.strip() or effective_top_k <= 0 or effective_candidate_k <= 0 or effective_rrf_top_n <= 0:
            return []

        queries = [q for q in (expanded_queries or [query]) if isinstance(q, str) and q.strip()]
        if not queries:
            queries = [query]

        # Multi-condition subquery decomposition path: retrieve & rerank each subquery independently, then fuse via RRF.
        if (
            len(queries) > 1
            and rag_config.enable_query_decomposition
            and not rag_config.enable_query_expansion
            and rag_config.enable_reranking
        ):
            per_subquery_ranked: list[list[Document]] = []
            all_doc_cands: list[Document] = []
            for sq in queries:
                try:
                    sq_docs = self.hybrid_retriever.search(
                        query=sq,
                        k=effective_candidate_k,
                        candidate_k=effective_candidate_k,
                        doc_type=doc_type,
                        file_name=file_name,
                    )
                except TypeError:
                    sq_docs = self.hybrid_retriever.search(
                        query=sq,
                        k=effective_candidate_k,
                        candidate_k=effective_candidate_k,
                    )
                all_doc_cands.extend(sq_docs)

                sq_tickets: list[Document] = []
                if rag_config.enable_ticket_retrieval and self.ticket_retriever is not None:
                    ticket_k = min(effective_candidate_k, rag_config.ticket_candidate_k)
                    sq_tickets = self.ticket_retriever.search(query=sq, k=ticket_k)

                if sq_docs and sq_tickets:
                    sq_cands = reciprocal_rank_fusion(
                        [sq_docs, sq_tickets],
                        k=rag_config.rrf_k,
                        weights=[1.0, rag_config.rrf_ticket_weight],
                        score_key="combined_rrf_score",
                    )
                else:
                    sq_cands = sq_docs or sq_tickets

                sq_cands = filter_documents(sq_cands, doc_type=doc_type, file_name=file_name)
                if sq_cands:
                    sq_reranked = self.reranker.rerank(
                        query=sq,
                        documents=sq_cands,
                        top_n=min(len(sq_cands), max(effective_top_k * 2, 10)),
                    )
                    per_subquery_ranked.append(sq_reranked)

            if not per_subquery_ranked:
                if diagnostics is not None:
                    diagnostics["doc_candidate_chunk_ids"] = []
                    diagnostics["rrf_chunk_ids"] = []
                    diagnostics["reranked_chunk_ids"] = []
                    diagnostics["final_chunk_ids"] = []
                return []

            ranked_docs = reciprocal_rank_fusion(
                per_subquery_ranked,
                k=rag_config.rrf_k,
                score_key="subquery_rrf_score",
            )
            if diagnostics is not None:
                diagnostics["subqueries"] = list(queries)
                diagnostics["doc_candidate_chunk_ids"] = [d.metadata.get("chunk_id") for d in all_doc_cands]
                diagnostics["rrf_chunk_ids"] = [d.metadata.get("chunk_id") for d in ranked_docs]
                diagnostics["reranked_chunk_ids"] = [
                    {
                        "chunk_id": d.metadata.get("chunk_id"),
                        "reranker_score": d.metadata.get("reranker_score"),
                        "subquery_rrf_score": d.metadata.get("subquery_rrf_score"),
                    }
                    for d in ranked_docs
                ]
            final_docs = ranked_docs[:effective_top_k]
            if diagnostics is not None:
                diagnostics["final_chunk_ids"] = [d.metadata.get("chunk_id") for d in final_docs]
            return final_docs

        # Step 1: Retrieve PDF/document candidates using metadata-aware hybrid search.
        if len(queries) > 1 and hasattr(self.hybrid_retriever, "search_multi"):
            doc_candidates = self.hybrid_retriever.search_multi(
                queries=queries,
                k=effective_rrf_top_n,
                candidate_k=effective_candidate_k,
                doc_type=doc_type,
                file_name=file_name,
            )
        else:
            try:
                doc_candidates = self.hybrid_retriever.search(
                    query=queries[0],
                    k=effective_rrf_top_n,
                    candidate_k=effective_candidate_k,
                    doc_type=doc_type,
                    file_name=file_name,
                    diagnostics=diagnostics,
                    rrf_top_n=effective_rrf_top_n,
                )
            except TypeError:
                # Backward compatibility for mock HybridRetrievers without filter/diagnostics/rrf_top_n kwargs
                try:
                    doc_candidates = self.hybrid_retriever.search(
                        query=queries[0],
                        k=effective_rrf_top_n,
                        candidate_k=effective_candidate_k,
                        doc_type=doc_type,
                        file_name=file_name,
                    )
                except TypeError:
                    doc_candidates = self.hybrid_retriever.search(
                        query=queries[0],
                        k=effective_rrf_top_n,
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
                score_key="combined_rrf_score",
            )
        else:
            candidates = doc_candidates or ticket_candidates

        # Step 4: Apply metadata filters (ensures ticket/mock candidates also respect filters).
        candidates = filter_documents(
            candidates,
            doc_type=doc_type,
            file_name=file_name,
        )

        if diagnostics is not None:
            diagnostics["doc_candidate_chunk_ids"] = [d.metadata.get("chunk_id") for d in doc_candidates]
            diagnostics["rrf_chunk_ids"] = [d.metadata.get("chunk_id") for d in candidates]
            if "rrf_results" not in diagnostics or ticket_candidates or doc_type or file_name:
                diagnostics["rrf_results"] = [
                    {
                        "chunk_id": (d.metadata or {}).get("chunk_id"),
                        "rank": rank,
                        "rrf_score": (d.metadata or {}).get("rrf_score"),
                        "combined_rrf_score": (d.metadata or {}).get("combined_rrf_score"),
                        "file_name": (d.metadata or {}).get("file_name"),
                        "document_type": (d.metadata or {}).get("document_type"),
                        "page": (d.metadata or {}).get("page"),
                    }
                    for rank, d in enumerate(candidates, start=1)
                ]

        if not candidates:
            if diagnostics is not None:
                diagnostics.setdefault("vector_results", [])
                diagnostics.setdefault("bm25_results", [])
                diagnostics["reranked_chunk_ids"] = []
                diagnostics["reranked_results"] = []
                diagnostics["filtering_strategy"] = "none"
                diagnostics["pre_filter_chunk_ids"] = []
                diagnostics["post_filter_chunk_ids"] = []
                diagnostics["removed_chunks"] = []
                diagnostics["final_chunk_ids"] = []
                diagnostics["final_results"] = []
            return []

        original_rank_by_key = {
            _document_key(d): rank
            for rank, d in enumerate(candidates, start=1)
        }

        # Step 5: Rerank all candidates by relevance to the primary query.
        if rag_config.enable_reranking:
            heading_by_id = {
                d.metadata.get("chunk_id"): d.metadata.get("section_heading")
                for d in getattr(self.hybrid_retriever, "documents", [])
                if d.metadata and d.metadata.get("chunk_id") is not None and d.metadata.get("section_heading")
            }
            if heading_by_id:
                for cand in candidates:
                    cid = cand.metadata.get("chunk_id") if cand.metadata else None
                    if cid is not None and not cand.metadata.get("section_heading") and cid in heading_by_id:
                        cand.metadata["section_heading"] = heading_by_id[cid]
            ranked_docs = self.reranker.rerank(
                query=query,
                documents=candidates,
                top_n=len(candidates),
            )
        else:
            ranked_docs = candidates

        if diagnostics is not None:
            diagnostics["reranked_chunk_ids"] = [
                {
                    "chunk_id": d.metadata.get("chunk_id"),
                    "reranker_score": d.metadata.get("reranker_score"),
                }
                for d in ranked_docs
            ]
            diagnostics["reranked_results"] = [
                {
                    "chunk_id": (d.metadata or {}).get("chunk_id"),
                    "original_rank": original_rank_by_key.get(_document_key(d)),
                    "rerank_position": pos,
                    "reranker_score": (d.metadata or {}).get("reranker_score"),
                    "file_name": (d.metadata or {}).get("file_name"),
                    "document_type": (d.metadata or {}).get("document_type"),
                }
                for pos, d in enumerate(ranked_docs, start=1)
            ]
            diagnostics["pre_filter_chunk_ids"] = [(d.metadata or {}).get("chunk_id") for d in ranked_docs]

        # Step 6: Remove documents below the configured relevance threshold.
        # Precedence: enable_adaptive_filtering takes explicit precedence over a fixed reranker_min_score.
        min_score = (
            settings.reranker_min_score
            if settings.reranker_min_score is not None
            else rag_config.reranker_min_score
        )

        filter_diag: dict | None = {} if diagnostics is not None else None
        pre_filter_docs = list(ranked_docs)

        if rag_config.enable_evidence_coverage_filtering and rag_config.enable_reranking:
            if min_score is not None:
                logging.getLogger(__name__).warning(
                    "Both enable_evidence_coverage_filtering=True and reranker_min_score=%s are configured; "
                    "evidence coverage-aware filtering takes precedence.",
                    min_score,
                )
            ranked_docs = evidence_coverage_filter_documents(
                query=query,
                documents=ranked_docs,
                min_returned_docs=rag_config.min_returned_docs,
                max_returned_docs=effective_top_k,
                relative_ratio=rag_config.adaptive_score_ratio,
                min_floor=rag_config.adaptive_min_floor,
                abstention_ceiling=rag_config.adaptive_abstention_ceiling,
                evidence_min_score=rag_config.evidence_recovery_min_score,
                redundancy_threshold=rag_config.evidence_redundancy_threshold,
                diagnostics=filter_diag,
            )
        elif rag_config.enable_adaptive_filtering and rag_config.enable_reranking:
            if min_score is not None:
                logging.getLogger(__name__).warning(
                    "Both enable_adaptive_filtering=True and reranker_min_score=%s are configured; "
                    "adaptive filtering takes precedence.",
                    min_score,
                )
            ranked_docs = adaptive_filter_documents(
                documents=ranked_docs,
                min_returned_docs=rag_config.min_returned_docs,
                max_returned_docs=effective_top_k,
                relative_ratio=rag_config.adaptive_score_ratio,
                min_floor=rag_config.adaptive_min_floor,
                abstention_ceiling=rag_config.adaptive_abstention_ceiling,
                strong_score_floor=rag_config.adaptive_strong_score_floor,
                drop_ratio=rag_config.adaptive_drop_ratio,
                diagnostics=filter_diag,
            )
        elif rag_config.enable_redundancy_filtering and rag_config.enable_reranking:
            if min_score is not None:
                logging.getLogger(__name__).warning(
                    "Both enable_redundancy_filtering=True and reranker_min_score=%s are configured; "
                    "redundancy filtering takes precedence.",
                    min_score,
                )
            ranked_docs = redundancy_filter_documents(
                query=query,
                documents=ranked_docs,
                min_returned_docs=rag_config.min_returned_docs,
                max_returned_docs=effective_top_k,
                min_floor=rag_config.adaptive_abstention_ceiling,
                abstention_ceiling=rag_config.adaptive_abstention_ceiling,
                redundancy_threshold=rag_config.evidence_redundancy_threshold,
                diagnostics=filter_diag,
            )
        elif min_score is not None and rag_config.enable_reranking:
            ranked_docs = filter_relevant_documents(
                documents=ranked_docs,
                min_score=min_score,
                min_keep=rag_config.min_relevant_docs,
                soft_floor=rag_config.reranker_soft_floor,
            )
            if filter_diag is not None:
                kept_obj_ids = {id(d) for d in ranked_docs}
                filter_diag["filtering_strategy"] = "fixed_threshold"
                filter_diag["removed_chunks"] = [
                    {
                        "chunk_id": (d.metadata or {}).get("chunk_id"),
                        "reason": (
                            "Below fixed threshold"
                            if isinstance((d.metadata or {}).get("reranker_score"), (int, float))
                            and not isinstance((d.metadata or {}).get("reranker_score"), bool)
                            else "Other explicitly identified reason: missing or invalid reranker score"
                        ),
                        "reranker_score": (d.metadata or {}).get("reranker_score"),
                    }
                    for d in pre_filter_docs
                    if id(d) not in kept_obj_ids
                ]
        elif filter_diag is not None:
            filter_diag["filtering_strategy"] = "none"
            filter_diag["removed_chunks"] = []

        # Step 7: Return only the highest-ranked relevant documents.
        final_docs = ranked_docs[:effective_top_k]
        if diagnostics is not None:
            diagnostics["filtering_strategy"] = (filter_diag or {}).get("filtering_strategy", "none")
            diagnostics["post_filter_chunk_ids"] = [(d.metadata or {}).get("chunk_id") for d in ranked_docs]
            removed_list = list((filter_diag or {}).get("removed_chunks", []))
            for extra_doc in ranked_docs[effective_top_k:]:
                removed_list.append(
                    {
                        "chunk_id": (extra_doc.metadata or {}).get("chunk_id"),
                        "reason": "Maximum document limit",
                        "reranker_score": (extra_doc.metadata or {}).get("reranker_score"),
                    }
                )
            diagnostics["removed_chunks"] = removed_list
            diagnostics["final_chunk_ids"] = [(d.metadata or {}).get("chunk_id") for d in final_docs]
            diagnostics["final_results"] = [
                {
                    "chunk_id": (d.metadata or {}).get("chunk_id"),
                    "rank": rank,
                    "reranker_score": (d.metadata or {}).get("reranker_score"),
                    "file_name": (d.metadata or {}).get("file_name"),
                    "document_type": (d.metadata or {}).get("document_type"),
                }
                for rank, d in enumerate(final_docs, start=1)
            ]
        return final_docs

    def search_with_query_processing(
        self,
        query: str,
        conversation_history: list[dict[str, str]] | None = None,
        top_k: int = 5,
        candidate_k: int = 20,
        document_type: str | None = None,
        file_name: str | None = None,
        include_diagnostics: bool = False,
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

            diag_payload: dict | None = {} if include_diagnostics else None

            if len(expanded_queries) > 1:
                documents = self.retrieve(
                    query=processed_query,
                    top_k=top_k,
                    candidate_k=candidate_k,
                    doc_type=document_type,
                    file_name=file_name,
                    expanded_queries=expanded_queries,
                    diagnostics=diag_payload,
                )
            else:
                documents = self.retrieve(
                    query=processed_query,
                    top_k=top_k,
                    candidate_k=candidate_k,
                    doc_type=document_type,
                    file_name=file_name,
                    diagnostics=diag_payload,
                )

            result_payload = {
                "original_query": query_result["original_query"],
                "processed_query": processed_query,
                "category": query_result["category"],
                "documents": documents,
            }
            if diag_payload is not None:
                result_payload["diagnostics"] = diag_payload
            return result_payload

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