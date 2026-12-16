from langchain_core.documents import Document

def filter_relevant_documents(
    documents: list[Document],
    min_score: float,
    min_keep: int = 0,
    soft_floor: float | None = None,
) -> list[Document]:
    """
    Keep documents whose cross-encoder score meets the threshold.

    When min_keep > 0 and fewer than min_keep documents meet min_score,
    optionally retain top-scoring candidates down to soft_floor so borderline
    queries do not lose useful context unnecessarily.
    """
    relevant_documents = []
    scored_documents = []

    for document in documents:
        score = document.metadata.get("reranker_score")

        if not isinstance(score, (int, float)):
            continue

        scored_documents.append((document, float(score)))
        if score >= min_score:
            relevant_documents.append(document)

    if min_keep > 0 and len(relevant_documents) < min_keep and scored_documents:
        floor = soft_floor if soft_floor is not None else min_score
        fallback = [
            doc
            for doc, score in sorted(scored_documents, key=lambda x: x[1], reverse=True)
            if score >= floor
        ]
        if fallback:
            return fallback[: max(min_keep, len(relevant_documents))]

    return relevant_documents

def has_sufficient_context(
    documents: list[Document],
    min_documents: int = 1
) -> bool:
    """Return whether enough relevant documents remain.""" 
    if min_documents < 1:
        raise ValueError("min_documents must be at least 1.")
    
    return len(documents) >= min_documents