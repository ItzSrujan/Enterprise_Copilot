"""
Unit tests for retrieval evaluation metrics and evaluate_retrieval pipeline.
Covers all edge cases:
- Perfect retrieval
- No relevant documents retrieved
- Partial retrieval
- Empty retrieved documents
- Empty ground truth
- Duplicate retrieved IDs
- Missing chunk IDs represented by None
- Fewer retrieved documents than K
- Correct reciprocal rank when placeholders exist
- Duplicate ground truth chunk IDs
- Type consistency between integer and string IDs
- Single-query Reciprocal Rank vs Dataset Mean Reciprocal Rank
"""

import pytest
from langchain_core.documents import Document

from backend.app.evaluation.metrics import (
    calculate_precision,
    calculate_recall,
    calculate_f1,
    calculate_reciprocal_rank,
    calculate_dataset_mrr,
    calculate_mrr,
    calculate_retrieval_metrics,
    normalize_chunk_id,
)
from backend.app.evaluation.retrieval_eval import evaluate_retrieval


def test_perfect_retrieval():
    """All retrieved documents are relevant and match ground truth."""
    retrieved_docs = [
        Document(page_content="doc 1", metadata={"chunk_id": 101}),
        Document(page_content="doc 2", metadata={"chunk_id": 102}),
        Document(page_content="doc 3", metadata={"chunk_id": 103}),
    ]
    relevant_ids = [101, 102, 103]

    result = evaluate_retrieval(retrieved_docs, relevant_ids)
    assert result["precision"] == 1.0
    assert result["recall"] == 1.0
    assert result["f1_score"] == 1.0
    assert result["reciprocal_rank"] == 1.0
    assert "mrr" not in result


def test_no_relevant_documents_retrieved():
    """Retrieved documents contain zero ground truth relevant chunks."""
    retrieved_docs = [
        Document(page_content="doc 1", metadata={"chunk_id": 201}),
        Document(page_content="doc 2", metadata={"chunk_id": 202}),
    ]
    relevant_ids = [101, 102]

    result = evaluate_retrieval(retrieved_docs, relevant_ids)
    assert result["precision"] == 0.0
    assert result["recall"] == 0.0
    assert result["f1_score"] == 0.0
    assert result["reciprocal_rank"] == 0.0


def test_partial_retrieval():
    """Subset of retrieved documents are relevant, and subset of relevant are retrieved."""
    retrieved_docs = [
        Document(page_content="doc 1", metadata={"chunk_id": 10}),  # Relevant (rank 1)
        Document(page_content="doc 2", metadata={"chunk_id": 99}),  # Not relevant (rank 2)
        Document(page_content="doc 3", metadata={"chunk_id": 20}),  # Relevant (rank 3)
    ]
    relevant_ids = [10, 20, 30, 40]  # 4 relevant in total

    result = evaluate_retrieval(retrieved_docs, relevant_ids)
    # 2 relevant out of 3 retrieved -> 2/3 = 0.6667
    assert result["precision"] == 0.6667
    # 2 retrieved out of 4 total relevant -> 2/4 = 0.5
    assert result["recall"] == 0.5
    # F1 = 2 * (2/3 * 0.5) / (2/3 + 0.5) = 2 * (1/3) / (7/6) = (2/3) / (7/6) = 4/7 = 0.5714
    assert result["f1_score"] == 0.5714
    # First relevant document is at rank 1 -> RR = 1.0
    assert result["reciprocal_rank"] == 1.0


def test_empty_retrieved_documents():
    """Empty retrieval results must safely return zeros without exceptions."""
    result = evaluate_retrieval([], [101, 102])
    assert result == {
        "precision": 0.0,
        "recall": 0.0,
        "f1_score": 0.0,
        "reciprocal_rank": 0.0,
    }


def test_empty_ground_truth():
    """Empty ground-truth relevant IDs must safely return zeros without ZeroDivisionError."""
    retrieved_docs = [
        Document(page_content="doc 1", metadata={"chunk_id": 101}),
        Document(page_content="doc 2", metadata={"chunk_id": 102}),
    ]
    result = evaluate_retrieval(retrieved_docs, [])
    assert result == {
        "precision": 0.0,
        "recall": 0.0,
        "f1_score": 0.0,
        "reciprocal_rank": 0.0,
    }


def test_duplicate_retrieved_ids_do_not_inflate_scores():
    """Duplicate retrieved chunk IDs must not inflate precision or recall."""
    retrieved_docs = [
        Document(page_content="doc 1", metadata={"chunk_id": 10}),
        Document(page_content="doc 1 duplicate", metadata={"chunk_id": 10}),
        Document(page_content="doc 2", metadata={"chunk_id": 20}),
    ]
    relevant_ids = [10, 20]

    result = evaluate_retrieval(retrieved_docs, relevant_ids)
    # 2 unique relevant documents retrieved out of 3 total retrieved slots -> 2/3
    assert result["precision"] == 0.6667
    # All 2 unique relevant documents were found -> 2/2 = 1.0
    assert result["recall"] == 1.0
    assert result["reciprocal_rank"] == 1.0


def test_missing_chunk_ids_represented_by_none():
    """Documents lacking chunk_id occupy denominator slots and do not count as relevant."""
    retrieved_docs = [
        Document(page_content="doc with id", metadata={"chunk_id": 10}),
        Document(page_content="doc missing id", metadata={}),  # missing chunk_id
        Document(page_content="doc with id 2", metadata={"chunk_id": 30}),
    ]
    relevant_ids = [10]

    result = evaluate_retrieval(retrieved_docs, relevant_ids)
    # 1 relevant retrieved out of 3 actual retrieved documents
    assert result["precision"] == 0.3333
    assert result["recall"] == 1.0
    assert result["reciprocal_rank"] == 1.0


def test_fewer_retrieved_documents_than_k():
    """When fewer documents are returned than requested K, denominator is actual count."""
    retrieved_docs = [
        Document(page_content="doc 1", metadata={"chunk_id": 10}),
        Document(page_content="doc 2", metadata={"chunk_id": 20}),
    ]
    relevant_ids = [10, 20]

    # Retrieval asked for k=5, but only 2 documents exist/returned
    result = evaluate_retrieval(retrieved_docs, relevant_ids, k=5)
    # Precision must be 2/2 = 1.0 (NOT 2/5 = 0.4!)
    assert result["precision"] == 1.0
    assert result["recall"] == 1.0
    assert result["f1_score"] == 1.0
    assert result["reciprocal_rank"] == 1.0


def test_correct_reciprocal_rank_when_placeholders_exist():
    """Placeholder None at rank 1 must preserve subsequent document at rank 2."""
    retrieved_docs = [
        Document(page_content="doc missing id", metadata={}),  # Rank 1: None
        Document(page_content="doc 2", metadata={"chunk_id": 20}),  # Rank 2: Relevant!
        Document(page_content="doc 3", metadata={"chunk_id": 30}),  # Rank 3
    ]
    relevant_ids = [20]

    result = evaluate_retrieval(retrieved_docs, relevant_ids)
    # First relevant document is at rank 2 -> RR = 1/2 = 0.5
    assert result["reciprocal_rank"] == 0.5
    assert result["precision"] == 0.3333
    assert result["recall"] == 1.0


def test_duplicate_chunk_ids_in_ground_truth():
    """Duplicate ground truth chunk IDs must be deduplicated and not penalize recall."""
    retrieved_docs = [
        Document(page_content="doc 1", metadata={"chunk_id": 10}),
        Document(page_content="doc 2", metadata={"chunk_id": 20}),
    ]
    # Ground truth contains duplicates: [10, 10, "10", 20]
    relevant_ids = [10, 10, "10", 20]

    result = evaluate_retrieval(retrieved_docs, relevant_ids)
    # Unique relevant count is 2 ({10, 20}), both retrieved -> recall = 1.0
    assert result["recall"] == 1.0
    assert result["precision"] == 1.0
    assert result["f1_score"] == 1.0


def test_type_consistency_string_and_int_ids():
    """Integer and string representations of the same chunk ID must match."""
    retrieved_docs = [
        Document(page_content="doc 1", metadata={"chunk_id": "10"}),  # string "10"
        Document(page_content="doc 2", metadata={"chunk_id": 20}),    # integer 20
        Document(page_content="ticket", metadata={"chunk_id": "TICK-50"}), # string ticket ID
    ]
    relevant_ids = [10, "20", "TICK-50"]  # mixed int and str

    result = evaluate_retrieval(retrieved_docs, relevant_ids)
    assert result["precision"] == 1.0
    assert result["recall"] == 1.0
    assert result["f1_score"] == 1.0
    assert result["reciprocal_rank"] == 1.0


def test_metadata_id_is_not_used_as_fallback_for_missing_chunk_id():
    """Only metadata['chunk_id'] is canonical; metadata['id'] must NOT be used as fallback."""
    retrieved_docs = [
        Document(page_content="doc with only id", metadata={"id": 10}),
        Document(page_content="doc with chunk_id", metadata={"chunk_id": 20}),
    ]
    relevant_ids = [10, 20]

    result = evaluate_retrieval(retrieved_docs, relevant_ids)
    # Only chunk_id=20 at rank 2 is recognized -> precision 1/2, recall 1/2, RR = 0.5
    assert result["precision"] == 0.5
    assert result["recall"] == 0.5
    assert result["reciprocal_rank"] == 0.5
    assert "mrr" not in result


def test_single_query_rr_vs_dataset_mrr():
    """Verify distinction between single-query Reciprocal Rank and dataset-level MRR."""
    # Query 1: first relevant at rank 1 -> RR = 1.0
    rr1 = calculate_reciprocal_rank([10, 20, 30], [10])
    assert rr1 == 1.0

    # Query 2: first relevant at rank 2 -> RR = 0.5
    rr2 = calculate_reciprocal_rank([10, 20, 30], [20])
    assert rr2 == 0.5

    # Query 3: no relevant retrieved -> RR = 0.0
    rr3 = calculate_reciprocal_rank([10, 20, 30], [99])
    assert rr3 == 0.0

    # Dataset-level MRR across the 3 queries = (1.0 + 0.5 + 0.0) / 3 = 0.5
    dataset_mrr = calculate_dataset_mrr([rr1, rr2, rr3])
    assert round(dataset_mrr, 4) == 0.5

    # calculate_mrr with dataset list
    assert round(calculate_mrr([rr1, rr2, rr3]), 4) == 0.5

    # calculate_mrr backward compatibility with single query
    assert calculate_mrr([10, 20, 30], [20]) == 0.5
