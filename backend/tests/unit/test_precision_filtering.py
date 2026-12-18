from langchain_core.documents import Document

from backend.app.core.config import settings
from backend.app.evaluation.metrics import calculate_precision_at_returned
from backend.app.rag.config import rag_config
from backend.app.rag.retrieval.filters import (
    adaptive_filter_documents,
    evidence_coverage_filter_documents,
    redundancy_filter_documents,
)
from backend.app.rag.retrieval.hybrid import HybridRetriever
from backend.app.rag.retrieval.retriever import DocRetriever


def _doc(cid: int, text: str, score: float, file_name: str = "policy.pdf", section: str = "") -> Document:
    return Document(
        page_content=text,
        metadata={
            "chunk_id": cid,
            "file_name": file_name,
            "document_type": "policies",
            "section_heading": section,
            "reranker_score": score,
        },
    )


def test_adaptive_filtering_strong_secondary_and_weak_cliff():
    docs = [
        _doc(1, "Primary strong evidence.", 0.98),
        _doc(2, "Strong secondary evidence.", 0.42),  # >= strong_score_floor (0.35)
        _doc(3, "Moderate evidence above cliff.", 0.28),  # >= 0.25*0.98 (0.245) and >= 0.20*0.42
        _doc(4, "Weak trailing noise.", 0.03),  # below min_floor (0.05) -> dropped
    ]
    kept = adaptive_filter_documents(
        docs,
        min_returned_docs=1,
        max_returned_docs=5,
        relative_ratio=0.25,
        min_floor=0.05,
        abstention_ceiling=0.02,
        strong_score_floor=0.35,
        drop_ratio=0.20,
    )
    assert [d.metadata["chunk_id"] for d in kept] == [1, 2, 3]

    # Empty & unanswerable (top score < abstention_ceiling)
    assert adaptive_filter_documents([], min_returned_docs=1, max_returned_docs=5) == []
    weak = [_doc(10, "Unrelated", 0.009), _doc(11, "Noise", 0.002)]
    assert adaptive_filter_documents(weak, abstention_ceiling=0.02) == []


def test_evidence_coverage_paraphrased_and_multi_vs_single_condition():
    # Multi-condition query with paraphrased/inflected terms ("refreshing" vs "refreshes", "approval" vs "approved")
    docs = [
        _doc(1, "Workforce demand forecast refreshes daily at 06:00.", 0.95, file_name="wfm.pdf", section="Refresh"),
        _doc(2, "Employee leave must be approved in People Portal.", 0.03, file_name="wfm.pdf", section="Leave"),
        _doc(3, "Unrelated parking badge rules.", 0.01, file_name="hr.pdf", section="Parking"),
    ]
    kept_multi = evidence_coverage_filter_documents(
        "When is the workforce forecast refreshing and where is leave approval stored?",
        docs,
        min_returned_docs=1,
        max_returned_docs=5,
        relative_ratio=0.25,
        min_floor=0.05,
        evidence_min_score=0.005,
    )
    assert [d.metadata["chunk_id"] for d in kept_multi] == [1, 2]

    # Single-condition query: weak unrelated doc is not recovered
    kept_single = evidence_coverage_filter_documents(
        "When is the workforce forecast refreshing?",
        docs,
        min_returned_docs=1,
        max_returned_docs=5,
        relative_ratio=0.25,
        min_floor=0.05,
        evidence_min_score=0.005,
    )
    assert [d.metadata["chunk_id"] for d in kept_single] == [1]


def test_redundancy_aware_selection_same_file_complementary_vs_duplicate():
    docs = [
        _doc(1, "MFA push fatigue alerts must be verified before approving sign-in.", 0.95, file_name="idm.pdf"),
        _doc(2, "MFA push fatigue alerts must be verified before approving sign in.", 0.88, file_name="trb.pdf"),
        _doc(3, "Hardware security keys require FIDO2 registration in KeyGate.", 0.40, file_name="idm.pdf"),
    ]
    kept = redundancy_filter_documents(
        "How should MFA push alerts and hardware security keys be handled?",
        docs,
        min_returned_docs=1,
        max_returned_docs=5,
        min_floor=0.02,
        abstention_ceiling=0.02,
        redundancy_threshold=0.80,
    )
    # Chunk 2 is suppressed as redundant across files; chunk 3 is kept despite sharing file_name="idm.pdf"
    assert [d.metadata["chunk_id"] for d in kept] == [1, 3]

    # Respects min/max limits
    kept_max1 = redundancy_filter_documents("MFA", docs, min_returned_docs=1, max_returned_docs=1)
    assert len(kept_max1) == 1


def test_filtering_precedence_and_precision_at_returned_denominator(monkeypatch):
    corpus = [
        _doc(1, "Alpha MFA policy details.", 0.90),
        _doc(2, "Alpha MFA policy details.", 0.80),
        _doc(3, "Beta KeyGate token expiration.", 0.50),
    ]

    class FakeReranker:
        def rerank(self, query, documents, top_n=5):
            return sorted(
                documents,
                key=lambda d: float((d.metadata or {}).get("reranker_score", 0.0)),
                reverse=True,
            )[:top_n]

    monkeypatch.setattr(rag_config, "enable_vector_search", False)
    monkeypatch.setattr(rag_config, "enable_bm25", True)
    monkeypatch.setattr(rag_config, "enable_ticket_retrieval", False)
    monkeypatch.setattr(rag_config, "enable_reranking", True)
    monkeypatch.setattr(rag_config, "enable_evidence_coverage_filtering", False)
    monkeypatch.setattr(rag_config, "enable_adaptive_filtering", False)
    monkeypatch.setattr(rag_config, "enable_redundancy_filtering", True)
    monkeypatch.setattr(rag_config, "reranker_min_score", 0.99)
    monkeypatch.setattr(settings, "reranker_min_score", 0.99)

    retriever = DocRetriever.__new__(DocRetriever)
    retriever.hybrid_retriever = HybridRetriever(documents=corpus)
    retriever.reranker = FakeReranker()
    retriever.ticket_retriever = None

    # enable_redundancy_filtering takes precedence over reranker_min_score=0.99
    diag: dict = {}
    out = retriever.retrieve("Alpha MFA Beta KeyGate", top_k=5, candidate_k=5, diagnostics=diag)
    assert diag["filtering_strategy"] == "redundancy"
    assert [d.metadata["chunk_id"] for d in out] == [1, 3]

    # Precision@Returned uses actual returned count (2), not fixed K=5
    assert calculate_precision_at_returned([1, 3], [1]) == 0.5
