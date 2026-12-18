from collections import defaultdict
from collections.abc import Sequence
from langchain_core.documents import Document


def _document_key(doc: Document) -> str:
    """
    Create a consistent identity across vector, BM25, and ticket results.

    - Persisted PostgreSQL document chunks use canonical `chunk_id`.
    - In-memory support tickets use `ticket_id` / ticket content.
    - Fallback uses normalized source path, page, and content.
    """
    metadata = doc.metadata or {}

    chunk_id = metadata.get("chunk_id")
    if chunk_id is not None and not isinstance(chunk_id, bool):
        return f"chunk:{chunk_id}"

    source_type = metadata.get("source_type")
    ticket_id = metadata.get("ticket_id")
    if source_type == "support_ticket" or ticket_id is not None:
        content = " ".join(doc.page_content.split())
        return f"ticket:{ticket_id or content}"

    file_path = (
        metadata.get("file_path")
        or metadata.get("source")
        or ""
    )
    file_path = str(file_path).replace("/", "\\").casefold()

    page = metadata.get("page", "")
    content = " ".join(doc.page_content.split())

    return f"doc:{file_path}|{page}|{content}"


def reciprocal_rank_fusion(
    result_lists: list[list[Document]],
    k: int = 60,
    weights: Sequence[float] | None = None,
    score_key: str = "rrf_score",
) -> list[Document]:
    if k <= 0:
        raise ValueError("K must be positive")

    if weights is not None and len(weights) != len(result_lists):
        raise ValueError("weights length must match result_lists length")

    scores: dict[str, float] = defaultdict(float)
    docs_by_key: dict[str, Document] = {}

    for list_idx, results in enumerate(result_lists):
        weight = float(weights[list_idx]) if weights is not None else 1.0
        if weight <= 0.0:
            continue

        seen_in_list: set[str] = set()

        for rank, doc in enumerate(results, start=1):
            key = _document_key(doc)
            # Prevent one retriever from scoring the same chunk twice.
            if key in seen_in_list:
                continue

            seen_in_list.add(key)

            # Weighted RRF score
            scores[key] += weight * (1.0 / (k + rank))

            # Keep the document representation for the final result.
            if key not in docs_by_key:
                docs_by_key[key] = doc

    ranked_keys = sorted(
        scores,
        key=lambda key: scores[key],
        reverse=True,
    )
    fused_docs = []
    for key in ranked_keys:
        doc = docs_by_key[key]
        if doc.metadata is None:
            doc.metadata = {}
        doc.metadata[score_key] = round(scores[key], 6)
        fused_docs.append(doc)
    return fused_docs