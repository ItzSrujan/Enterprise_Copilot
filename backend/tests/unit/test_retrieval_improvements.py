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
    assert rag_config.enable_query_expansion is False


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


def test_expand_query_splits_multipart_questions(monkeypatch):
    monkeypatch.setattr(rag_config, "enable_query_expansion", True)
    monkeypatch.setattr(rag_config, "enable_llm_query_expansion", False)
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
    monkeypatch.setattr(rag_config, "enable_query_expansion", True)
    monkeypatch.setattr(rag_config, "enable_llm_query_expansion", False)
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
    monkeypatch.setattr(rag_config, "enable_query_expansion", True)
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


def test_csv_ticket_ingestion_preserves_logical_record_without_orphan_split(tmp_path, monkeypatch):
    from backend.app.models.document import Document as DocumentModel
    from backend.app.services import document_service

    csv_file = tmp_path / "tickets.csv"
    long_desc = "Purchase order approval missing for laptop request. " * 14
    csv_file.write_text(
        "ticket_id,subject,description,assigned_group,tags\n"
        f"TCK-10001,PO missing,{long_desc},Procurement Operations,purchase-order;approval\n",
        encoding="utf-8",
    )

    captured_chunks = []

    def fake_store_chunk(chunks):
        captured_chunks.extend(chunks)
        return len(chunks)

    monkeypatch.setattr(document_service, "store_chunk", fake_store_chunk)
    monkeypatch.setattr(document_service, "refresh_hybrid_retrievers", lambda: 0)

    mock_db = MagicMock()
    doc = DocumentModel(
        id=1,
        file_name="tickets.csv",
        file_path=str(csv_file),
        document_type="tickets",
        status="pending",
        chunk_count=0,
        content_hash="hash1",
    )
    res = document_service.ingest_document(mock_db, doc)
    assert res.status == "completed"
    assert res.chunk_count == 1
    assert len(captured_chunks) == 1
    assert "TCK-10001" in captured_chunks[0].page_content
    assert "Procurement Operations" in captured_chunks[0].page_content


def test_per_stage_retrieval_diagnostics_for_q05_q06_q09(monkeypatch):
    from backend.app.core.config import settings
    monkeypatch.setattr(settings, "reranker_min_score", None)
    monkeypatch.setattr(rag_config, "reranker_min_score", None)

    retriever = DocRetriever.__new__(DocRetriever)
    mock_hybrid = MagicMock()
    mock_hybrid.search.return_value = [
        Document(page_content="Forecast inputs", metadata={"chunk_id": 154, "document_type": "product_docs", "file_name": "wfm.pdf"}),
        Document(page_content="People Portal leave", metadata={"chunk_id": 155, "document_type": "product_docs", "file_name": "wfm.pdf"}),
        Document(page_content="Phishing evidence", metadata={"chunk_id": 295, "document_type": "troubleshooting", "file_name": "sec.pdf"}),
        Document(page_content="Lost device details", metadata={"chunk_id": 297, "document_type": "troubleshooting", "file_name": "sec.pdf"}),
        Document(page_content="TCK-10001 Procurement Operations", metadata={"chunk_id": 345, "document_type": "tickets", "file_name": "tickets.csv"}),
    ]
    mock_ticket = MagicMock()
    mock_ticket.search.return_value = []
    mock_reranker = MagicMock()
    mock_reranker.rerank.side_effect = lambda query, documents, top_n: [
        Document(page_content=d.page_content, metadata={**d.metadata, "reranker_score": 0.9 - idx * 0.1})
        for idx, d in enumerate(documents[:top_n])
    ]

    retriever.hybrid_retriever = mock_hybrid
    retriever.ticket_retriever = mock_ticket
    retriever.reranker = mock_reranker

    out = retriever.search_with_query_processing(
        query="What evidence must be captured for phishing and lost devices?",
        top_k=5,
        candidate_k=20,
        include_diagnostics=True,
    )
    assert "diagnostics" in out
    diag = out["diagnostics"]
    assert diag["doc_candidate_chunk_ids"] == [154, 155, 295, 297, 345]
    assert diag["rrf_chunk_ids"] == [154, 155, 295, 297, 345]
    assert len(diag["reranked_chunk_ids"]) == 5
    assert diag["final_chunk_ids"] == [154, 155, 295, 297, 345]


def test_multi_condition_query_decomposition_and_simple_query_passthrough():
    from backend.app.rag.query.processor import decompose_multi_condition_query

    simple = "What is the MFA policy?"
    assert decompose_multi_condition_query(simple) == [simple]

    q05 = (
        "What historical inputs drive workforce demand forecasts, "
        "and which system remains authoritative for approved employee leave versus the published schedule?"
    )
    parts_05 = decompose_multi_condition_query(q05)
    assert len(parts_05) == 3
    assert parts_05[0] == q05
    assert "workforce demand forecasts" in parts_05[1]
    assert "approved employee leave" in parts_05[2]

    q06 = (
        "What evidence must be captured when an employee reports a suspected phishing email, "
        "and what details are recorded if a company laptop goes missing?"
    )
    parts_06 = decompose_multi_condition_query(q06)
    assert len(parts_06) == 3
    assert "phishing" in parts_06[1]
    assert "company laptop" in parts_06[2]


def test_chunk_documents_preserves_section_heading_and_cross_encoder_uses_context():
    from backend.app.rag.ingestion.chunker import chunk_documents
    from backend.app.rag.reranking.cross_encoder import CrossEncoderReranker

    doc = Document(
        page_content=(
            "2. Suspected phishing\n"
            + ("Capture sender address, display name, and message ID. " * 25)
        ),
        metadata={"file_name": "TRB-SEC-004.pdf", "page": 0},
    )
    chunks = chunk_documents([doc], chunk_size=300, chunk_overlap=50)
    assert len(chunks) >= 2
    # Second chunk starts mid-section but still inherits section_heading
    assert chunks[0].metadata.get("section_heading") == "2. Suspected phishing"
    assert chunks[1].metadata.get("section_heading") == "2. Suspected phishing"

    reranker = CrossEncoderReranker.__new__(CrossEncoderReranker)
    captured_pairs = []

    class _FakeModel:
        def predict(self, pairs, show_progress_bar=False):
            captured_pairs.extend(pairs)
            return [0.9 for _ in pairs]

    reranker.model = _FakeModel()
    reranker.rerank("phishing evidence", [chunks[1]], top_n=1)
    assert len(captured_pairs) == 1
    assert "[2. Suspected phishing]" in captured_pairs[0][1]


def test_subquery_rerank_rrf_regression_for_q05_q06(monkeypatch):
    from backend.app.core.config import settings
    monkeypatch.setattr(settings, "reranker_min_score", None)
    monkeypatch.setattr(rag_config, "reranker_min_score", None)
    monkeypatch.setattr(rag_config, "enable_query_expansion", False)
    monkeypatch.setattr(rag_config, "enable_query_decomposition", True)

    retriever = DocRetriever.__new__(DocRetriever)
    c154 = Document(page_content="Forecast inputs", metadata={"chunk_id": 154, "file_name": "PRD-WFM-403.pdf"})
    c155 = Document(page_content="People Portal leave", metadata={"chunk_id": 155, "file_name": "PRD-WFM-403.pdf"})

    mock_hybrid = MagicMock()
    mock_hybrid.search.side_effect = lambda query, **kw: [c154, c155]
    mock_ticket = MagicMock()
    mock_ticket.search.return_value = []

    mock_reranker = MagicMock()
    def fake_rerank(query, documents, top_n):
        if "forecast" in query.lower() and "leave" not in query.lower():
            ordered = [c154, c155]
            scores = [0.98, 0.20]
        else:
            ordered = [c155, c154]
            scores = [0.99, 0.20]
        return [
            Document(page_content=d.page_content, metadata={**d.metadata, "reranker_score": s})
            for d, s in zip(ordered[:top_n], scores[:top_n])
        ]
    mock_reranker.rerank.side_effect = fake_rerank

    retriever.hybrid_retriever = mock_hybrid
    retriever.ticket_retriever = mock_ticket
    retriever.reranker = mock_reranker

    res = retriever.search_with_query_processing(
        query="What historical inputs drive workforce demand forecasts, and which system remains authoritative for approved employee leave?",
        top_k=5,
        candidate_k=20,
        include_diagnostics=True,
    )
    got_ids = [d.metadata["chunk_id"] for d in res["documents"]]
    assert 154 in got_ids and 155 in got_ids
    assert len(res["diagnostics"]["subqueries"]) == 3


def test_precision_at_returned_and_dynamic_top_k_cap(monkeypatch):
    from backend.app.evaluation.retrieval_eval import evaluate_retrieval_with_returned

    docs = [
        Document(page_content="rel", metadata={"chunk_id": 10, "reranker_score": 0.9}),
        Document(page_content="irrel", metadata={"chunk_id": 20, "reranker_score": 0.2}),
    ]
    res = evaluate_retrieval_with_returned(docs, [10], k=5)
    assert res["returned_count"] == 2
    assert res["precision_at_returned"] == 0.5
    assert res["relevant_retrieved_ids"] == [10]
    assert res["irrelevant_retrieved_ids"] == [20]

    from backend.app.core.config import settings
    monkeypatch.setattr(settings, "reranker_min_score", 0.5)
    monkeypatch.setattr(rag_config, "max_returned_docs", 5)
    monkeypatch.setattr(rag_config, "reranker_min_score", 0.5)
    monkeypatch.setattr(rag_config, "min_relevant_docs", 1)
    monkeypatch.setattr(rag_config, "reranker_soft_floor", 0.5)

    retriever = DocRetriever.__new__(DocRetriever)
    mock_hybrid = MagicMock()
    mock_hybrid.documents = []
    mock_hybrid.search.return_value = [
        Document(page_content=f"d{i}", metadata={"chunk_id": i})
        for i in range(1, 8)
    ]
    mock_ticket = MagicMock()
    mock_ticket.search.return_value = []
    mock_reranker = MagicMock()
    mock_reranker.rerank.side_effect = lambda query, documents, top_n: [
        Document(page_content=d.page_content, metadata={**d.metadata, "reranker_score": 0.9 if idx < 2 else 0.1})
        for idx, d in enumerate(documents[:top_n])
    ]
    retriever.hybrid_retriever = mock_hybrid
    retriever.ticket_retriever = mock_ticket
    retriever.reranker = mock_reranker

    # Even if caller requests top_k=10, dynamic threshold + max_returned_docs=5 caps cleanly
    out = retriever.retrieve("test query", top_k=10, candidate_k=20)
    assert len(out) == 2
    assert [d.metadata["chunk_id"] for d in out] == [1, 2]


def test_adaptive_filtering_simple_multi_condition_and_unanswerable(monkeypatch, caplog):
    import logging
    from backend.app.core.config import Settings, settings
    from backend.app.rag.config import RAGConfig
    from backend.app.rag.retrieval.filters import adaptive_filter_documents

    # 1. Empty RERANKER_MIN_SCORE maps to None
    s_empty = Settings(_env_file=None, database_url="sqlite:///:memory:", openrouter_api_key="k", openrouter_model="m", jwt_secret_key="j", reranker_min_score="")
    assert s_empty.reranker_min_score is None
    r_empty = RAGConfig(_env_file=None, reranker_min_score="   ", reranker_soft_floor="")
    assert r_empty.reranker_min_score is None
    assert r_empty.reranker_soft_floor is None

    # 2. Strong vs weak scores: prunes weak tail without padding all 5 slots
    docs = [
        Document(page_content="Strong 1", metadata={"chunk_id": 1, "reranker_score": 0.96}),
        Document(page_content="Strong 2", metadata={"chunk_id": 2, "reranker_score": 0.62}),
        Document(page_content="Weak 3", metadata={"chunk_id": 3, "reranker_score": 0.12}),
        Document(page_content="Weak 4", metadata={"chunk_id": 4, "reranker_score": 0.03}),
    ]
    kept = adaptive_filter_documents(docs, min_returned_docs=1, max_returned_docs=5, relative_ratio=0.25, min_floor=0.05)
    assert [d.metadata["chunk_id"] for d in kept] == [1, 2]

    # 3. Minimum and maximum returned document bounds
    borderline = [
        Document(page_content="B1", metadata={"chunk_id": 11, "reranker_score": 0.04}),
        Document(page_content="B2", metadata={"chunk_id": 12, "reranker_score": 0.03}),
    ]
    kept_min = adaptive_filter_documents(borderline, min_returned_docs=2, max_returned_docs=5, min_floor=0.10, abstention_ceiling=0.02)
    assert [d.metadata["chunk_id"] for d in kept_min] == [11, 12]

    many_strong = [Document(page_content=f"S{i}", metadata={"chunk_id": i, "reranker_score": 0.95}) for i in range(1, 8)]
    kept_max = adaptive_filter_documents(many_strong, min_returned_docs=1, max_returned_docs=3)
    assert len(kept_max) == 3

    # 4. Empty retrieval & NaN/missing scores & unanswerable (below abstention_ceiling)
    assert adaptive_filter_documents([], min_returned_docs=1, max_returned_docs=5) == []
    nan_docs = [Document(page_content="Bad", metadata={"chunk_id": 99, "reranker_score": float("nan")})]
    assert adaptive_filter_documents(nan_docs) == []
    unans = [Document(page_content="Irrelevant", metadata={"chunk_id": 50, "reranker_score": 0.005})]
    assert adaptive_filter_documents(unans, min_returned_docs=1, abstention_ceiling=0.02) == []

    # 5. Integration: adaptive disabled vs enabled + explicit precedence over fixed threshold
    retriever = DocRetriever.__new__(DocRetriever)
    mock_hybrid = MagicMock()
    mock_hybrid.documents = []
    mock_hybrid.search.return_value = docs
    mock_ticket = MagicMock()
    mock_ticket.search.return_value = []
    mock_reranker = MagicMock()
    mock_reranker.rerank.side_effect = lambda query, documents, top_n: list(documents[:top_n])
    retriever.hybrid_retriever = mock_hybrid
    retriever.ticket_retriever = mock_ticket
    retriever.reranker = mock_reranker

    # Adaptive disabled + no fixed threshold -> baseline returns all 4
    monkeypatch.setattr(rag_config, "enable_adaptive_filtering", False)
    monkeypatch.setattr(settings, "reranker_min_score", None)
    monkeypatch.setattr(rag_config, "reranker_min_score", None)
    out_base = retriever.retrieve("test", top_k=5, candidate_k=20)
    assert [d.metadata["chunk_id"] for d in out_base] == [1, 2, 3, 4]

    # Adaptive enabled + fixed threshold 0.005 -> adaptive takes precedence and logs warning
    monkeypatch.setattr(rag_config, "enable_adaptive_filtering", True)
    monkeypatch.setattr(settings, "reranker_min_score", 0.005)
    with caplog.at_level(logging.WARNING):
        out_adapt = retriever.retrieve("test", top_k=5, candidate_k=20)
    assert [d.metadata["chunk_id"] for d in out_adapt] == [1, 2]
    assert any("adaptive filtering takes precedence" in rec.message for rec in caplog.records)


def test_evidence_coverage_filtering(monkeypatch):
    from backend.app.core.config import settings
    from backend.app.rag.retrieval.filters import evidence_coverage_filter_documents

    # 1. Multi-condition query + complementary low-scoring chunk + redundant chunk
    docs = [
        Document(
            page_content="Approved employee leave remains authoritative in People Portal.",
            metadata={"chunk_id": 155, "file_name": "wfm.pdf", "section_heading": "Schedule publication", "reranker_score": 0.98},
        ),
        # Highly redundant near-duplicate without new query terms -> should be suppressed
        Document(
            page_content="Approved employee leave remains authoritative in People Portal schedule.",
            metadata={"chunk_id": 156, "file_name": "wfm.pdf", "section_heading": "Schedule publication", "reranker_score": 0.70},
        ),
        # Complementary lower-scoring chunk covering "workforce", "forecast", "inputs"
        Document(
            page_content="Workforce demand forecast inputs use historical contact volume and shrinkage.",
            metadata={"chunk_id": 154, "file_name": "wfm.pdf", "section_heading": "Forecast inputs", "reranker_score": 0.03},
        ),
        # Low-scoring noise with no uncovered query evidence
        Document(
            page_content="Unrelated office parking badge policy.",
            metadata={"chunk_id": 99, "file_name": "hr.pdf", "section_heading": "Parking", "reranker_score": 0.01},
        ),
    ]
    kept = evidence_coverage_filter_documents(
        "What historical inputs drive workforce demand forecast, and where is approved employee leave?",
        docs,
        min_returned_docs=1,
        max_returned_docs=5,
        relative_ratio=0.25,
        min_floor=0.05,
        evidence_min_score=0.005,
        redundancy_threshold=0.75,
    )
    assert [d.metadata["chunk_id"] for d in kept] == [155, 154]

    # 2. Single-condition query keeps strong hit and drops weak unrelated tail
    single_docs = [
        Document(page_content="MFA requires an authenticator app.", metadata={"chunk_id": 1, "reranker_score": 0.95}),
        Document(page_content="Unrelated vendor onboarding steps.", metadata={"chunk_id": 2, "reranker_score": 0.02}),
    ]
    kept_single = evidence_coverage_filter_documents("What does MFA require?", single_docs)
    assert [d.metadata["chunk_id"] for d in kept_single] == [1]

    # 3. Unanswerable & empty retrieval
    assert evidence_coverage_filter_documents("Any query", []) == []
    unans = [Document(page_content="Unrelated", metadata={"chunk_id": 50, "reranker_score": 0.005})]
    assert evidence_coverage_filter_documents("Secret CEO bonus?", unans, abstention_ceiling=0.02) == []

    # 4. Feature disabled behavior in DocRetriever
    retriever = DocRetriever.__new__(DocRetriever)
    mock_hybrid = MagicMock()
    mock_hybrid.documents = []
    mock_hybrid.search.return_value = docs
    mock_ticket = MagicMock()
    mock_ticket.search.return_value = []
    mock_reranker = MagicMock()
    mock_reranker.rerank.side_effect = lambda query, documents, top_n: list(documents[:top_n])
    retriever.hybrid_retriever = mock_hybrid
    retriever.ticket_retriever = mock_ticket
    retriever.reranker = mock_reranker

    monkeypatch.setattr(rag_config, "enable_evidence_coverage_filtering", False)
    monkeypatch.setattr(rag_config, "enable_adaptive_filtering", False)
    monkeypatch.setattr(settings, "reranker_min_score", None)
    monkeypatch.setattr(rag_config, "reranker_min_score", None)
    out_disabled = retriever.retrieve("test", top_k=5, candidate_k=20)
    assert len(out_disabled) == 4

    monkeypatch.setattr(rag_config, "enable_evidence_coverage_filtering", True)
    out_enabled = retriever.retrieve(
        "What historical inputs drive workforce demand forecast, and where is approved employee leave?",
        top_k=5,
        candidate_k=20,
    )
    assert [d.metadata["chunk_id"] for d in out_enabled] == [155, 154]
