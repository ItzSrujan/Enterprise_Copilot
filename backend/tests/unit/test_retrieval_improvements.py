from unittest.mock import MagicMock
from langchain_core.documents import Document

from backend.app.evaluation.metrics import calculate_ndcg, calculate_retrieval_metrics
from backend.app.rag.config import rag_config
from backend.app.rag.guardrails.relevance import filter_relevant_documents
from backend.app.rag.query.processor import (
    expand_query,
    expand_query_with_llm,
    is_complex_query,
    process_query,
)
from backend.app.rag.retrieval.bm25 import BM25Retriever
from backend.app.rag.retrieval.fusion import reciprocal_rank_fusion
from backend.app.rag.retrieval.retriever import DocRetriever


def test_rag_config_defaults():
    assert rag_config.retrieval_top_k == 5
    assert rag_config.vector_candidate_k == 20
    assert rag_config.bm25_candidate_k == 20
    assert rag_config.rrf_k == 60
    assert rag_config.enable_query_expansion is True


def test_bm25_tokenization_handles_punctuation_and_identifiers():
    docs = [
        Document(
            page_content="Error TRB-IT-001: corporate sign-in MFA lockout?",
            metadata={"chunk_id": 1, "document_type": "troubleshooting", "file_name": "trb_it.pdf"},
        ),
        Document(
            page_content="Annual leave carry-forward policy for remote staff.",
            metadata={"chunk_id": 2, "document_type": "policies", "file_name": "pol_hr.pdf"},
        ),
        Document(
            page_content="Vendor onboarding and procurement approval workflow.",
            metadata={"chunk_id": 3, "document_type": "policies", "file_name": "pol_fin.pdf"},
        ),
    ]
    bm25 = BM25Retriever(docs)
    hits = bm25.search("TRB-IT-001 MFA lockout", k=1)
    assert len(hits) == 1
    assert hits[0].metadata["chunk_id"] == 1
    assert hits[0].metadata["bm25_score"] > 0


def test_bm25_pre_filters_by_doc_type_and_file_name():
    docs = [
        Document(
            page_content="Password reset policy for employees.",
            metadata={"chunk_id": 1, "document_type": "policies", "file_name": "pol.pdf"},
        ),
        Document(
            page_content="Password reset FAQ for employees.",
            metadata={"chunk_id": 2, "document_type": "faq", "file_name": "faq.pdf"},
        ),
    ]
    bm25 = BM25Retriever(docs)
    hits = bm25.search("password reset", k=5, doc_type="faq")
    assert [d.metadata["chunk_id"] for d in hits] == [2]


def test_weighted_rrf_attaches_score_and_respects_weights():
    d1 = Document(page_content="Doc 1", metadata={"chunk_id": 10})
    d2 = Document(page_content="Doc 2", metadata={"chunk_id": 20})
    fused = reciprocal_rank_fusion([[d1], [d2]], k=60, weights=[2.0, 1.0])
    assert fused[0].metadata["chunk_id"] == 10
    assert fused[0].metadata["rrf_score"] > fused[1].metadata["rrf_score"]


def test_expand_query_splits_multipart_questions():
    q = "What is the RTO for critical systems? How often are disaster recovery drills run?"
    expanded = expand_query(q)
    assert len(expanded) == 3
    assert expanded[0] == q
    assert "What is the RTO for critical systems" in expanded[1]

    pq = process_query(q)
    assert pq["category"] == "policies"
    assert len(pq["expanded_queries"]) == 3


def test_relevance_soft_floor_preserves_borderline_docs_and_rejects_noise():
    docs = [
        Document(page_content="Borderline", metadata={"reranker_score": -0.2}),
        Document(page_content="Noise", metadata={"reranker_score": -4.5}),
    ]
    strict = filter_relevant_documents(docs, min_score=0.0)
    assert strict == []

    soft = filter_relevant_documents(docs, min_score=0.0, min_keep=1, soft_floor=-1.0)
    assert len(soft) == 1
    assert soft[0].page_content == "Borderline"


def test_calculate_ndcg_and_retrieval_metrics():
    ndcg_perfect = calculate_ndcg([10, 20, 30], [10, 20], k=3)
    ndcg_shifted = calculate_ndcg([99, 10, 20], [10, 20], k=3)
    assert round(ndcg_perfect, 4) == 1.0
    assert 0.0 < ndcg_shifted < 1.0

    metrics = calculate_retrieval_metrics([10, 99, 20], [10, 20], k=3)
    assert metrics["precision"] == round(2 / 3, 4)


def test_doc_retriever_search_with_query_processing_uses_expanded_queries_and_fuses_tickets(monkeypatch):
    from backend.app.core.config import settings
    monkeypatch.setattr(settings, "reranker_min_score", None)
    monkeypatch.setattr(rag_config, "reranker_min_score", None)
    retriever = DocRetriever.__new__(DocRetriever)
    mock_hybrid = MagicMock()
    mock_hybrid.search_multi.return_value = [
        Document(page_content="MFA policy", metadata={"chunk_id": 1, "document_type": "policies", "file_name": "pol.pdf"}),
    ]
    mock_ticket = MagicMock()
    mock_ticket.search.return_value = [
        Document(page_content="Ticket TKT-1 MFA", metadata={"source_type": "support_ticket", "ticket_id": "TKT-1"}),
    ]
    mock_reranker = MagicMock()
    mock_reranker.rerank.side_effect = lambda query, documents, top_n: documents[:top_n]

    retriever.hybrid_retriever = mock_hybrid
    retriever.ticket_retriever = mock_ticket
    retriever.reranker = mock_reranker

    result = retriever.search_with_query_processing(
        query="What is the MFA policy? How do I reset MFA?",
        top_k=5,
        candidate_k=10,
    )
    assert mock_hybrid.search_multi.called
    assert len(result["documents"]) == 2


def test_is_complex_query_detects_simple_vs_complex():
    assert is_complex_query("What is the MFA policy?") is False
    assert is_complex_query("What is the RTO? How often are DR drills run?") is True
    assert is_complex_query("Compare standard vs expedited escalation SLAs") is True
    assert is_complex_query("What is the vendor onboarding approval policy and how do employees configure MFA?") is True


def test_simple_query_uses_default_rewriter_without_expansion_llm(monkeypatch):
    monkeypatch.setattr(rag_config, "enable_llm_query_expansion", True)
    called = {"expansion": False}

    def fake_expand(q):
        called["expansion"] = True
        return [q]

    monkeypatch.setattr("backend.app.rag.query.processor.expand_query_with_llm", fake_expand)
    res = process_query("What is the MFA policy?")
    assert res["query_complexity"] == "simple"
    assert res["expansion_model"] is None
    assert res["expanded_queries"] == ["What is the MFA policy?"]
    assert called["expansion"] is False


def test_complex_query_routes_to_configured_expansion_model_and_falls_back(monkeypatch):
    monkeypatch.setattr(rag_config, "enable_llm_query_expansion", True)
    monkeypatch.setattr(rag_config, "query_expansion_model", "meta-llama/llama-3.3-70b-instruct:free")

    mock_chain = MagicMock()
    mock_chain.invoke.return_value = '["RTO targets in business continuity policy", "disaster recovery drill frequency"]'
    captured = {}

    def fake_get_chain(model_name):
        captured["model_name"] = model_name
        return mock_chain

    monkeypatch.setattr("backend.app.rag.query.processor.get_query_expansion_chain", fake_get_chain)
    res = process_query("What is the RTO target? How often are DR drills conducted?")
    assert res["query_complexity"] == "complex"
    assert res["expansion_model"] == "meta-llama/llama-3.3-70b-instruct:free"
    assert captured["model_name"] == "meta-llama/llama-3.3-70b-instruct:free"
    assert len(res["expanded_queries"]) == 3

    # Verify fail-safe fallback when expansion LLM fails
    mock_chain.invoke.side_effect = RuntimeError("provider error")
    fallback_res = expand_query_with_llm("What is the RTO target? How often are DR drills conducted?")
    assert len(fallback_res) == 3
