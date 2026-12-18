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



def _clause_overlap_ratio(clause: str, text: str) -> float:
    import re

    clause_tokens = {
        t for t in re.findall(r"[a-z0-9]+", (clause or "").lower()) if len(t) > 2
    }
    if not clause_tokens:
        return 0.0
    doc_tokens = set(re.findall(r"[a-z0-9]+", (text or "").lower()))
    return len(clause_tokens & doc_tokens) / len(clause_tokens)


def adaptive_filter_documents(
    query: str,
    documents: list[Document],
    *,
    max_docs: int = 5,
    simple_floor: float = 0.05,
    simple_relative_ratio: float = 0.25,
    multi_floor: float = 0.02,
    clause_protect_floor: float = 0.01,
    abstention_ceiling: float = 0.02,
    fallback_min_keep: int = 1,
) -> list[Document]:
    """
    Adaptively filter reranked documents based on query complexity and
    multi-condition clause coverage:
    - Simple queries use a tighter relative + floor cutoff to prune trailing noise.
    - Multi-condition queries protect the best-matching chunk for each sub-clause
      so secondary evidence is not pruned by a dominant first clause.
    - Unanswerable/very-low-confidence queries (top_score < abstention_ceiling)
      return [] to support safe abstention; otherwise fallback_min_keep is preserved.
    """
    if not documents or max_docs <= 0:
        return []

    from backend.app.rag.query.processor import decompose_multi_condition_query

    clauses = decompose_multi_condition_query(query, max_subqueries=4)
    sub_clauses = clauses[1:] if len(clauses) > 1 else []
    is_multi = len(sub_clauses) >= 2

    scored = [
        (idx, doc, float(doc.metadata.get("reranker_score", 0.0)))
        for idx, doc in enumerate(documents)
    ]
    top_score = max(sc for _, _, sc in scored)

    if top_score < abstention_ceiling:
        return []

    selected_indices: set[int] = set()

    if is_multi:
        cutoff = max(multi_floor, top_score * (simple_relative_ratio * 0.5))
        for idx, _, sc in scored:
            if sc >= cutoff:
                selected_indices.add(idx)

        # Protect the best chunk covering each distinct sub-clause
        for clause in sub_clauses:
            best_idx = None
            best_key = (0.0, -1.0)
            for idx, doc, sc in scored:
                if sc < clause_protect_floor:
                    continue
                overlap = _clause_overlap_ratio(clause, doc.page_content)
                if overlap >= 0.2 and (overlap, sc) > best_key:
                    best_key = (overlap, sc)
                    best_idx = idx
            if best_idx is not None:
                selected_indices.add(best_idx)
    else:
        cutoff = max(simple_floor, top_score * simple_relative_ratio)
        for idx, _, sc in scored:
            if sc >= cutoff:
                selected_indices.add(idx)

    if not selected_indices and fallback_min_keep > 0:
        top_fallback = sorted(scored, key=lambda x: x[2], reverse=True)[:fallback_min_keep]
        selected_indices.update(idx for idx, _, _ in top_fallback)

    ordered = [doc for idx, doc, _ in scored if idx in selected_indices]
    return ordered[:max_docs]
