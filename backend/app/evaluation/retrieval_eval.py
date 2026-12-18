from typing import Any
from langchain_core.documents import Document

from backend.app.evaluation.metrics import (
    calculate_retrieval_metrics,
    normalize_chunk_id,
)


def evaluate_retrieval(
    retrieved_documents: list[Document],
    relevant_chunk_ids: list[int | str],
    k: int | None = None,
) -> dict[str, float]:
    """
    Evaluate retrieval quality against ground-truth chunk IDs.

    Maintains alignment between document ranking positions and precision denominator,
    preserving placeholder slots (None) for retrieved documents that lack chunk ID metadata.
    Normalizes chunk IDs to ensure consistent integer/string type matching across
    retrieved documents and ground truth.
    """
    retrieved_ids: list[int | str | None] = []

    # Deduplicate and normalize ground truth relevant IDs while preserving order
    seen_relevant: set[Any] = set()
    normalized_relevant_ids: list[int | str] = []
    for cid in relevant_chunk_ids:
        norm = normalize_chunk_id(cid)
        if norm is not None and norm not in seen_relevant:
            seen_relevant.add(norm)
            normalized_relevant_ids.append(norm)

    for document in retrieved_documents:
        metadata = getattr(document, "metadata", None)
        chunk_id = metadata.get("chunk_id") if isinstance(metadata, dict) else None

        norm_id = normalize_chunk_id(chunk_id)
        if norm_id is not None:
            retrieved_ids.append(norm_id)
        else:
            # Preserve ranking position when chunk ID is missing or invalid
            retrieved_ids.append(None)

    return calculate_retrieval_metrics(
        retrieved_ids=retrieved_ids,
        relevant_ids=normalized_relevant_ids,
        retrieved_count=len(retrieved_documents),
        k=k,
    )



def evaluate_retrieval_with_returned(
    retrieved_documents: list[Document],
    relevant_chunk_ids: list[int | str],
    k: int | None = None,
) -> dict:
    """
    Evaluate single-query retrieval with standard K-based metrics plus
    Precision@Returned, returned_count, and per-query relevant/irrelevant chunk IDs.
    """
    base = evaluate_retrieval(retrieved_documents, relevant_chunk_ids, k=k)
    retrieved_ids = [
        normalize_chunk_id(doc.metadata.get("chunk_id")) if isinstance(getattr(doc, "metadata", None), dict) else None
        for doc in retrieved_documents
    ]
    relevant_set = {
        nid for nid in (normalize_chunk_id(cid) for cid in relevant_chunk_ids) if nid is not None
    }
    relevant_hits = [cid for cid in retrieved_ids if cid is not None and cid in relevant_set]
    irrelevant_hits = [cid for cid in retrieved_ids if cid is None or cid not in relevant_set]

    from backend.app.evaluation.metrics import calculate_precision_at_returned

    return {
        **base,
        "precision_at_returned": calculate_precision_at_returned(retrieved_ids, relevant_chunk_ids),
        "returned_count": len(retrieved_ids),
        "relevant_retrieved_ids": relevant_hits,
        "irrelevant_retrieved_ids": irrelevant_hits,
    }
