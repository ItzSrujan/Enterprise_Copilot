import math
from typing import Any, Sequence


def normalize_chunk_id(val: Any) -> int | str | None:
    """
    Normalize chunk ID to ensure type consistency across retrieved and relevant IDs.

    Converts integer-compatible IDs (e.g. 10, '10', 10.0) to int,
    cleans non-empty string IDs (e.g. 'TICK-101'), and maps empty/invalid/None to None.
    """
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        if val.is_integer():
            return int(val)
        return str(val)
    if isinstance(val, str):
        val_stripped = val.strip()
        if not val_stripped:
            return None
        if val_stripped.isdigit() or (val_stripped.startswith("-") and val_stripped[1:].isdigit()):
            try:
                return int(val_stripped)
            except ValueError:
                return val_stripped
        return val_stripped
    try:
        return str(val)
    except Exception:
        return None


def calculate_precision(
    retrieved_ids: Sequence[Any],
    relevant_ids: Sequence[Any],
    retrieved_count: int | None = None,
    k: int | None = None,
) -> float:
    """
    Calculate Precision@K.

    Denominator uses the actual number of retrieved results (not K when fewer than K are returned).
    None placeholders count towards the denominator but are never counted as relevant.
    Duplicate retrieved IDs do not inflate the precision score.
    """
    if k is not None:
        if k <= 0:
            return 0.0
        retrieved_ids = list(retrieved_ids)[:k]
        if retrieved_count is not None:
            retrieved_count = min(retrieved_count, k)

    denominator = (
        retrieved_count
        if retrieved_count is not None
        else len(retrieved_ids)
    )

    if denominator <= 0:
        return 0.0

    relevant_set = {
        norm_id
        for norm_id in (normalize_chunk_id(cid) for cid in relevant_ids)
        if norm_id is not None
    }
    if not relevant_set:
        return 0.0

    seen_relevant: set[Any] = set()
    relevant_retrieved = 0

    for chunk_id in retrieved_ids:
        norm_id = normalize_chunk_id(chunk_id)
        if norm_id is not None and norm_id in relevant_set:
            if norm_id not in seen_relevant:
                seen_relevant.add(norm_id)
                relevant_retrieved += 1

    return relevant_retrieved / denominator


def calculate_recall(
    retrieved_ids: Sequence[Any],
    relevant_ids: Sequence[Any],
    k: int | None = None,
) -> float:
    """
    Calculate Recall@K.

    Recall uses the total number of unique ground-truth relevant chunk IDs.
    Duplicate retrieved IDs do not inflate the score.
    Empty relevant ID lists safely return 0.0.
    """
    if not relevant_ids:
        return 0.0

    relevant_set = {
        norm_id
        for norm_id in (normalize_chunk_id(cid) for cid in relevant_ids)
        if norm_id is not None
    }
    if not relevant_set:
        return 0.0

    if k is not None:
        if k <= 0:
            return 0.0
        retrieved_ids = list(retrieved_ids)[:k]

    retrieved_set = {
        norm_id
        for norm_id in (normalize_chunk_id(cid) for cid in retrieved_ids)
        if norm_id is not None
    }

    relevant_retrieved = len(retrieved_set.intersection(relevant_set))
    return relevant_retrieved / len(relevant_set)


def calculate_f1(
    precision: float,
    recall: float,
) -> float:
    """
    Calculate F1 score from precision and recall.
    Safely handles zero denominator when precision + recall == 0.
    """
    if precision <= 0.0 or recall <= 0.0:
        return 0.0

    sum_pr = precision + recall
    if sum_pr == 0.0:
        return 0.0

    return 2.0 * (precision * recall) / sum_pr


def calculate_reciprocal_rank(
    retrieved_ids: Sequence[Any],
    relevant_ids: Sequence[Any],
    k: int | None = None,
) -> float:
    """
    Calculate Reciprocal Rank (RR) for a single query.

    Uses original 1-based ranking positions. None placeholders preserve
    true ranking positions and do not shift subsequent document ranks.
    """
    relevant_set = {
        norm_id
        for norm_id in (normalize_chunk_id(cid) for cid in relevant_ids)
        if norm_id is not None
    }
    if not relevant_set:
        return 0.0

    if k is not None:
        if k <= 0:
            return 0.0
        retrieved_ids = list(retrieved_ids)[:k]

    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        norm_id = normalize_chunk_id(chunk_id)
        if norm_id is not None and norm_id in relevant_set:
            return 1.0 / rank

    return 0.0


def calculate_dataset_mrr(
    query_reciprocal_ranks: Sequence[float],
) -> float:
    """
    Calculate Mean Reciprocal Rank (MRR) across multiple queries in a dataset.
    """
    if not query_reciprocal_ranks:
        return 0.0

    return sum(query_reciprocal_ranks) / len(query_reciprocal_ranks)


def calculate_mrr(
    retrieved_ids_or_ranks: Sequence[Any],
    relevant_ids: Sequence[Any] | None = None,
    k: int | None = None,
) -> float:
    """
    Calculate Reciprocal Rank (single query) or Mean Reciprocal Rank (dataset level).

    1. Single query (backward compatibility): calculate_mrr(retrieved_ids, relevant_ids, k=None)
    2. Multi-query dataset: calculate_mrr([rr1, rr2, ...])
    """
    if relevant_ids is not None:
        return calculate_reciprocal_rank(retrieved_ids_or_ranks, relevant_ids, k=k)

    return calculate_dataset_mrr(retrieved_ids_or_ranks)


def calculate_ndcg(
    retrieved_ids: Sequence[Any],
    relevant_ids: Sequence[Any],
    k: int | None = None,
) -> float:
    """
    Calculate Normalized Discounted Cumulative Gain (NDCG@K) for binary relevance.
    Duplicate retrieved IDs are not counted as additional relevant hits.
    """
    relevant_set = {
        norm_id
        for norm_id in (normalize_chunk_id(cid) for cid in relevant_ids)
        if norm_id is not None
    }
    if not relevant_set:
        return 0.0

    if k is not None:
        if k <= 0:
            return 0.0
        retrieved_ids = list(retrieved_ids)[:k]

    if not retrieved_ids:
        return 0.0

    dcg = 0.0
    seen_relevant: set[Any] = set()
    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        norm_id = normalize_chunk_id(chunk_id)
        if norm_id is not None and norm_id in relevant_set and norm_id not in seen_relevant:
            seen_relevant.add(norm_id)
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(len(relevant_set), len(retrieved_ids))
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    if idcg == 0.0:
        return 0.0

    return dcg / idcg


def calculate_retrieval_metrics(
    retrieved_ids: Sequence[Any],
    relevant_ids: Sequence[Any],
    retrieved_count: int | None = None,
    k: int | None = None,
) -> dict[str, float]:
    """Calculate all retrieval metrics for a single query."""
    precision = calculate_precision(
        retrieved_ids, relevant_ids, retrieved_count=retrieved_count, k=k
    )

    recall = calculate_recall(
        retrieved_ids, relevant_ids, k=k
    )

    f1 = calculate_f1(precision, recall)

    rr = calculate_reciprocal_rank(
        retrieved_ids, relevant_ids, k=k
    )

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "reciprocal_rank": round(rr, 4),
    }



def calculate_precision_at_returned(
    retrieved_ids: Sequence[Any],
    relevant_ids: Sequence[Any],
) -> float:
    """
    Calculate Precision@Returned: relevant unique hits divided by actual
    number of returned documents (without padding to a fixed K).
    """
    return calculate_precision(retrieved_ids, relevant_ids, k=None)
