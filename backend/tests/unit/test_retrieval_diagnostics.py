from langchain_core.documents import Document

from backend.app.evaluation.retrieval_diagnostics import (
    aggregate_diagnostics_report,
    analyze_query_diagnostics,
    classify_chunk_history,
)
from backend.app.rag.config import rag_config
from backend.app.rag.retrieval.filters import (
    adaptive_filter_documents,
    evidence_coverage_filter_documents,
)
from backend.app.rag.retrieval.hybrid import HybridRetriever
from backend.app.rag.retrieval.retriever import DocRetriever


def _doc(cid: int, text: str, **meta) -> Document:
    m = {"chunk_id": cid, "file_name": "doc.pdf", "document_type": "policies", "page": 1}
    m.update(meta)
    return Document(page_content=text, metadata=m)


def test_classify_chunk_history_all_stages_and_failure_flags():
    diagnostics = {
        "vector_results": [
            {"chunk_id": 10, "rank": 1, "vector_score": 0.91},
            {"chunk_id": 20, "rank": 2, "vector_score": 0.80},
            {"chunk_id": 30, "rank": 3, "vector_score": 0.72},
        ],
        "bm25_results": [
            {"chunk_id": 10, "rank": 1, "bm25_score": 12.0},
            {"chunk_id": 40, "rank": 2, "bm25_score": 9.5},
            {"chunk_id": 50, "rank": 3, "bm25_score": 8.0},
        ],
        "rrf_results": [
            {"chunk_id": 10, "rank": 1, "rrf_score": 0.032},
            {"chunk_id": 20, "rank": 2, "rrf_score": 0.016},
            {"chunk_id": 40, "rank": 3, "rrf_score": 0.015},
            {"chunk_id": 50, "rank": 4, "rrf_score": 0.014},
        ],
        "reranked_results": [
            {"chunk_id": 10, "original_rank": 1, "rerank_position": 1, "reranker_score": 0.95},
            {"chunk_id": 40, "original_rank": 3, "rerank_position": 2, "reranker_score": 0.03},
            {"chunk_id": 50, "original_rank": 4, "rerank_position": 6, "reranker_score": 0.01},
        ],
        "removed_chunks": [
            {"chunk_id": 40, "reason": "Below adaptive threshold", "reranker_score": 0.03},
            {"chunk_id": 50, "reason": "Below adaptive threshold", "reranker_score": 0.01},
        ],
        "final_results": [
            {"chunk_id": 10, "rank": 1, "reranker_score": 0.95},
        ],
    }

    # 10: reached final retrieval
    h10 = classify_chunk_history(10, diagnostics, top_k=5)
    assert h10["flags"] == ["SUCCESS"]
    assert h10["in_vector"] and h10["in_bm25"] and h10["in_rrf"] and h10["in_final"]
    assert h10["final_rank"] == 1

    # 30: in vector only, dropped during RRF fusion
    h30 = classify_chunk_history(30, diagnostics, top_k=5)
    assert "BM25_MISS" in h30["flags"]
    assert "FUSION_DROP" in h30["flags"]
    assert h30["terminal_stage"] == "FUSION_DROP"

    # 40: vector miss, survived RRF, top-5 rerank, removed by filter
    h40 = classify_chunk_history(40, diagnostics, top_k=5)
    assert "VECTOR_MISS" in h40["flags"]
    assert "FILTER_REMOVAL" in h40["flags"]
    assert h40["removal_reason"] == "Below adaptive threshold"
    assert h40["terminal_stage"] == "FILTER_REMOVAL"

    # 50: vector miss, demoted by reranker outside top-5 AND removed by filter
    h50 = classify_chunk_history(50, diagnostics, top_k=5)
    assert "VECTOR_MISS" in h50["flags"]
    assert "RERANK_DEMOTION" in h50["flags"]
    assert "FILTER_REMOVAL" in h50["flags"]
    assert h50["significantly_demoted"] is True

    # 99: missed by both vector and BM25
    h99 = classify_chunk_history(99, diagnostics, top_k=5)
    assert h99["flags"] == ["VECTOR_MISS", "BM25_MISS"]
    assert h99["terminal_stage"] == "BOTH_RETRIEVERS_MISS"


def test_filter_diagnostics_removal_reasons():
    docs = [
        _doc(1, "Workforce demand forecast uses historical volume.", reranker_score=0.95),
        _doc(2, "Workforce demand forecast uses historical volume.", reranker_score=0.80),
        _doc(3, "Approved leave is authoritative in People Portal.", reranker_score=0.03),
        _doc(4, "Office parking badge policy.", reranker_score=0.01),
    ]

    adapt_diag: dict = {}
    adapt_kept = adaptive_filter_documents(
        docs,
        min_returned_docs=1,
        max_returned_docs=5,
        relative_ratio=0.25,
        min_floor=0.05,
        abstention_ceiling=0.02,
        diagnostics=adapt_diag,
    )
    assert [d.metadata["chunk_id"] for d in adapt_kept] == [1, 2]
    assert adapt_diag["filtering_strategy"] == "adaptive"
    assert {r["chunk_id"]: r["reason"] for r in adapt_diag["removed_chunks"]} == {
        3: "Below adaptive threshold",
        4: "Below adaptive threshold",
    }

    ev_diag: dict = {}
    ev_kept = evidence_coverage_filter_documents(
        "What drives workforce demand forecast and where is approved leave?",
        docs,
        min_returned_docs=1,
        max_returned_docs=5,
        relative_ratio=0.25,
        min_floor=0.05,
        abstention_ceiling=0.02,
        evidence_min_score=0.005,
        redundancy_threshold=0.80,
        diagnostics=ev_diag,
    )
    assert [d.metadata["chunk_id"] for d in ev_kept] == [1, 3]
    reasons = {r["chunk_id"]: r["reason"] for r in ev_diag["removed_chunks"]}
    assert reasons[2] == "Redundancy suppression"
    assert reasons[4] == "Failed evidence coverage recovery"


def test_empty_and_unanswerable_diagnostics_and_disabled_equivalence(monkeypatch):
    # Empty retrieval diagnostics
    empty_record = analyze_query_diagnostics(
        question_id="Q_EMPTY",
        question="Unknown policy question",
        relevant_chunk_ids=[101],
        diagnostics={},
        final_documents=[],
        is_answerable=True,
        top_k=5,
    )
    assert empty_record["missed_count"] == 1
    assert empty_record["chunk_histories"][0]["flags"] == ["VECTOR_MISS", "BM25_MISS"]

    # Unanswerable question handling
    unans_record = analyze_query_diagnostics(
        question_id="Q_UNANS",
        question="What is the CEO's favorite coffee?",
        relevant_chunk_ids=[],
        diagnostics={"final_results": [{"chunk_id": 5, "rank": 1, "reranker_score": 0.1}]},
        final_documents=[_doc(5, "Irrelevant")],
        is_answerable=False,
        top_k=5,
    )
    report = aggregate_diagnostics_report("Baseline", [empty_record, unans_record])
    sm = report["summary_metrics"]
    assert sm["total_questions"] == 2
    assert sm["answerable_questions"] == 1
    assert sm["unanswerable_questions"] == 1
    assert sm["unanswerable_avg_returned"] == 1.0
    assert sm["unanswerable_false_positive_rate"] == 1.0

    # Diagnostics disabled must produce identical results to diagnostics enabled
    corpus = [
        _doc(1, "Reset MFA tokens via KeyGate self-service portal."),
        _doc(2, "Expense receipts must be submitted within 14 days."),
    ]

    class FakeReranker:
        def rerank(self, query, documents, top_n=5):
            out = []
            for idx, d in enumerate(documents):
                m = dict(d.metadata or {})
                m["reranker_score"] = 0.9 - idx * 0.2
                out.append(Document(page_content=d.page_content, metadata=m))
            return out[:top_n]

    from backend.app.core.config import settings

    monkeypatch.setattr(rag_config, "enable_vector_search", False)
    monkeypatch.setattr(rag_config, "enable_bm25", True)
    monkeypatch.setattr(rag_config, "enable_ticket_retrieval", False)
    monkeypatch.setattr(rag_config, "enable_reranking", True)
    monkeypatch.setattr(rag_config, "enable_adaptive_filtering", False)
    monkeypatch.setattr(rag_config, "enable_evidence_coverage_filtering", False)
    monkeypatch.setattr(rag_config, "reranker_min_score", None)
    monkeypatch.setattr(settings, "reranker_min_score", None)

    retriever = DocRetriever.__new__(DocRetriever)
    retriever.hybrid_retriever = HybridRetriever(documents=corpus)
    retriever.reranker = FakeReranker()
    retriever.ticket_retriever = None

    no_diag_docs = retriever.retrieve("How do I reset MFA tokens?", top_k=5, candidate_k=5, diagnostics=None)
    diag_payload: dict = {}
    with_diag_docs = retriever.retrieve("How do I reset MFA tokens?", top_k=5, candidate_k=5, diagnostics=diag_payload)

    assert [d.metadata["chunk_id"] for d in no_diag_docs] == [d.metadata["chunk_id"] for d in with_diag_docs]
    assert diag_payload["vector_results"] == []
    assert [r["chunk_id"] for r in diag_payload["bm25_results"]] == [1, 2]
    assert [r["chunk_id"] for r in diag_payload["rrf_results"]] == [1, 2]
    assert [r["chunk_id"] for r in diag_payload["reranked_results"]] == [1, 2]
    assert diag_payload["filtering_strategy"] == "none"
    assert [r["chunk_id"] for r in diag_payload["final_results"]] == [1, 2]


def test_configurable_rrf_top_n_and_candidate_preservation(monkeypatch):
    from backend.app.core.config import settings

    assert rag_config.rrf_top_n == 20

    corpus = [
        _doc(10, "Alpha policy overview."),
        _doc(20, "Beta policy overview."),
        _doc(30, "Gamma policy overview."),
        _doc(40, "Delta target evidence for multi-doc query."),
        _doc(50, "Epsilon unrelated note."),
    ]

    # Mock vector search returning [10, 20, 30] and BM25 returning [10, 20, 40]
    # RRF scores: 10 & 20 appear in both; 30 & 40 appear in one each.
    vec_docs = [_doc(10, "Alpha policy overview."), _doc(20, "Beta policy overview."), _doc(30, "Gamma policy overview.")]
    monkeypatch.setattr(
        "backend.app.rag.retrieval.hybrid.similarity_search",
        lambda **kwargs: list(vec_docs[: kwargs.get("k", 3)]),
    )
    monkeypatch.setattr(rag_config, "enable_vector_search", True)
    monkeypatch.setattr(rag_config, "enable_bm25", True)
    monkeypatch.setattr(rag_config, "enable_ticket_retrieval", False)
    monkeypatch.setattr(rag_config, "enable_reranking", True)
    monkeypatch.setattr(rag_config, "enable_adaptive_filtering", False)
    monkeypatch.setattr(rag_config, "enable_evidence_coverage_filtering", False)
    monkeypatch.setattr(rag_config, "reranker_min_score", None)
    monkeypatch.setattr(settings, "reranker_min_score", None)

    hybrid = HybridRetriever(documents=corpus)

    # Backward-compatible k=2 truncation
    narrow = hybrid.search("Delta target evidence", k=2, candidate_k=3)
    assert len(narrow) == 2

    # Expanded rrf_top_n=4 preserves ordering and retains chunk 40
    expanded_diag: dict = {}
    expanded = hybrid.search("Delta target evidence", k=2, candidate_k=3, rrf_top_n=4, diagnostics=expanded_diag)
    assert len(expanded) == 4
    expanded_ids = [d.metadata["chunk_id"] for d in expanded]
    assert expanded_ids[:2] == [d.metadata["chunk_id"] for d in narrow]
    assert 40 in expanded_ids

    class ScoreChunk40Reranker:
        def rerank(self, query, documents, top_n=5):
            out = []
            for d in documents:
                m = dict(d.metadata or {})
                m["reranker_score"] = 0.99 if m.get("chunk_id") == 40 else 0.2
                out.append(Document(page_content=d.page_content, metadata=m))
            out.sort(key=lambda doc: doc.metadata["reranker_score"], reverse=True)
            return out[:top_n]

    retriever = DocRetriever.__new__(DocRetriever)
    retriever.hybrid_retriever = hybrid
    retriever.reranker = ScoreChunk40Reranker()
    retriever.ticket_retriever = None

    # With rrf_top_n=2, chunk 40 is truncated before CrossEncoder
    diag_2: dict = {}
    final_2 = retriever.retrieve("Delta target evidence", top_k=2, candidate_k=3, rrf_top_n=2, diagnostics=diag_2)
    assert len(final_2) == 2
    assert 40 not in [d.metadata["chunk_id"] for d in final_2]
    assert 40 in diag_2["rrf_dropped_chunk_ids"]

    # With rrf_top_n=4, chunk 40 survives RRF, reaches CrossEncoder, and final output remains top_k=2
    diag_4: dict = {}
    final_4 = retriever.retrieve("Delta target evidence", top_k=2, candidate_k=3, rrf_top_n=4, diagnostics=diag_4)
    assert len(final_4) == 2
    assert final_4[0].metadata["chunk_id"] == 40
    assert len(diag_4["reranked_results"]) == 4


def test_cross_encoder_context_enrichment_formatting_and_default(monkeypatch):
    from backend.app.rag.reranking.cross_encoder import (
        CrossEncoderReranker,
        format_reranker_passage,
    )

    assert rag_config.enable_reranker_context_enrichment is False

    doc = _doc(
        297,
        "Lost or stolen device must be reported immediately.",
        file_name="8cf8f303443f4169b3357a1ee81d35bd_TRB-SEC-004_troubleshooting_guide_suspected_phishing_malware_and_lost_devices.pdf",
        document_type="troubleshooting",
        section_heading="Lost or stolen device",
    )

    default_text = format_reranker_passage(doc, enrich_context=False)
    assert default_text == "[Lost or stolen device]\nLost or stolen device must be reported immediately."

    enriched_text = format_reranker_passage(doc, enrich_context=True)
    assert "Document: TRB-SEC-004 troubleshooting guide suspected phishing malware and lost devices" in enriched_text
    assert "Type: troubleshooting" in enriched_text
    assert "Section: Lost or stolen device" in enriched_text
    assert enriched_text.endswith("Lost or stolen device must be reported immediately.")
    assert "8cf8f303443f4169b3357a1ee81d35bd" not in enriched_text

    captured_pairs = []

    class DummyModel:
        def predict(self, pairs, show_progress_bar=False):
            captured_pairs.append(list(pairs))
            return [0.85 for _ in pairs]

    reranker = CrossEncoderReranker.__new__(CrossEncoderReranker)
    reranker.model_name = "dummy"
    reranker.model = DummyModel()

    reranker.rerank("lost device", [doc], top_n=5, enrich_context=False)
    reranker.rerank("lost device", [doc], top_n=5, enrich_context=True)

    assert captured_pairs[0][0][1] == default_text
    assert captured_pairs[1][0][1] == enriched_text
