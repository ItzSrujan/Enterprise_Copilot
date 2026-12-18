from langchain_core.documents import Document

def filter_documents(
    documents: list[Document],
    doc_type: str | None = None,
    file_name: str | None = None
) -> list[Document]:
    filtered = documents
    
    if doc_type:
        filtered = [
            document
            for document in filtered
            if document.metadata.get("document_type") == doc_type
        ]
    
    if file_name:
        filtered = [
            document
            for document in filtered
            if document.metadata.get("file_name") == file_name
        ]
    
    return filtered


import math


def adaptive_filter_documents(
    documents: list[Document],
    *,
    min_returned_docs: int = 1,
    max_returned_docs: int = 5,
    relative_ratio: float = 0.25,
    min_floor: float = 0.05,
    abstention_ceiling: float = 0.02,
    strong_score_floor: float = 0.35,
    drop_ratio: float = 0.20,
    score_key: str = "reranker_score",
    diagnostics: dict | None = None,
) -> list[Document]:
    """
    Adaptively filter reranked documents using per-query reranker score distribution.

    - Preserves ranking order.
    - Returns [] when top score is below abstention_ceiling (weak/unanswerable).
    - Computes a dynamic per-query cutoff max(min_floor, top_score * relative_ratio).
    - Respects min_returned_docs and max_returned_docs without padding weak tail chunks.
    """
    if not documents or max_returned_docs <= 0:
        if diagnostics is not None:
            diagnostics["filtering_strategy"] = "adaptive"
            diagnostics["removed_chunks"] = []
        return []

    effective_min = max(0, min(min_returned_docs, max_returned_docs))

    scored: list[tuple[Document, float]] = []
    invalid_docs: list[Document] = []
    for doc in documents:
        meta = doc.metadata or {}
        raw_score = meta.get(score_key)
        if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
            invalid_docs.append(doc)
            continue
        val = float(raw_score)
        if math.isnan(val) or math.isinf(val):
            invalid_docs.append(doc)
            continue
        scored.append((doc, val))

    if not scored:
        if diagnostics is not None:
            diagnostics["filtering_strategy"] = "adaptive"
            diagnostics["removed_chunks"] = [
                {
                    "chunk_id": (d.metadata or {}).get("chunk_id"),
                    "reason": "Other explicitly identified reason: missing or invalid reranker score",
                    "reranker_score": (d.metadata or {}).get(score_key),
                }
                for d in invalid_docs
            ]
        return []

    top_score = max(sc for _, sc in scored)
    if top_score < abstention_ceiling:
        if diagnostics is not None:
            diagnostics["filtering_strategy"] = "adaptive"
            diagnostics["cutoff"] = abstention_ceiling
            diagnostics["removed_chunks"] = [
                {
                    "chunk_id": (d.metadata or {}).get("chunk_id"),
                    "reason": "Below adaptive threshold",
                    "reranker_score": sc,
                }
                for d, sc in scored
            ] + [
                {
                    "chunk_id": (d.metadata or {}).get("chunk_id"),
                    "reason": "Other explicitly identified reason: missing or invalid reranker score",
                    "reranker_score": (d.metadata or {}).get(score_key),
                }
                for d in invalid_docs
            ]
        return []

    cutoff = max(min_floor, top_score * relative_ratio)
    retained: list[Document] = []
    prev_sc = top_score
    for doc, sc in scored:
        if sc < min_floor:
            continue
        is_strong = sc >= strong_score_floor
        if not is_strong and sc < cutoff:
            continue
        if not is_strong and len(retained) >= effective_min and sc < prev_sc * drop_ratio:
            break
        retained.append(doc)
        prev_sc = sc

    if len(retained) < effective_min:
        retained = [
            doc
            for doc, sc in scored[:effective_min]
            if sc >= abstention_ceiling
        ]

    final_retained = retained[:max_returned_docs]

    if diagnostics is not None:
        retained_ids = {id(d) for d in final_retained}
        all_retained_ids = {id(d) for d in retained}
        removed: list[dict] = []
        for doc, sc in scored:
            if id(doc) in retained_ids:
                continue
            reason = (
                "Maximum document limit"
                if id(doc) in all_retained_ids
                else "Below adaptive threshold"
            )
            removed.append(
                {
                    "chunk_id": (doc.metadata or {}).get("chunk_id"),
                    "reason": reason,
                    "reranker_score": sc,
                }
            )
        for doc in invalid_docs:
            removed.append(
                {
                    "chunk_id": (doc.metadata or {}).get("chunk_id"),
                    "reason": "Other explicitly identified reason: missing or invalid reranker score",
                    "reranker_score": (doc.metadata or {}).get(score_key),
                }
            )
        diagnostics["filtering_strategy"] = "adaptive"
        diagnostics["cutoff"] = cutoff
        diagnostics["removed_chunks"] = removed

    return final_retained


import re

_EVIDENCE_STOPWORDS = {
    "what", "which", "who", "whom", "whose", "when", "where", "why", "how",
    "can", "could", "does", "did", "will", "would", "should", "shall", "may",
    "are", "was", "were", "been", "being", "have", "has", "had", "the", "and",
    "for", "with", "from", "that", "this", "these", "those", "into", "onto",
    "than", "then", "there", "their", "about", "under", "over", "between",
    "versus", "must", "only", "any", "all", "not", "but", "before", "after",
    "during", "when", "while", "if", "unless", "until",
}


def _stem_token(tok: str) -> str:
    for suffix in ("ation", "ment", "ness", "ings", "ing", "ies", "ied", "ers", "es", "ed", "ly", "s"):
        if len(tok) > len(suffix) + 3 and tok.endswith(suffix):
            if suffix in ("ies", "ied"):
                return tok[:-3] + "y"
            return tok[: -len(suffix)]
    return tok


def _content_tokens(text: str) -> set[str]:
    return {
        _stem_token(tok)
        for tok in re.findall(r"[a-z0-9]+", (text or "").lower())
        if len(tok) > 2 and tok not in _EVIDENCE_STOPWORDS
    }


def _jaccard_similarity(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    union = len(a | b)
    return len(a & b) / union if union > 0 else 0.0


def evidence_coverage_filter_documents(
    query: str,
    documents: list[Document],
    *,
    min_returned_docs: int = 1,
    max_returned_docs: int = 5,
    relative_ratio: float = 0.25,
    min_floor: float = 0.05,
    abstention_ceiling: float = 0.02,
    evidence_min_score: float = 0.005,
    redundancy_threshold: float = 0.80,
    score_key: str = "reranker_score",
    diagnostics: dict | None = None,
) -> list[Document]:
    """
    Evidence coverage-aware filtering (zero LLM calls):
    1. Retains high-confidence non-redundant chunks above max(min_floor, top_score * relative_ratio).
    2. Recovers lower-scoring chunks (>= evidence_min_score) when they cover distinct
       query evidence terms or distinct section_heading/file_name context needed by the query.
    3. Suppresses near-duplicate chunks (Jaccard >= redundancy_threshold without new evidence).
    4. Returns [] if top_score < abstention_ceiling; preserves ranking order.
    """
    if not documents or max_returned_docs <= 0:
        if diagnostics is not None:
            diagnostics["filtering_strategy"] = "evidence_coverage"
            diagnostics["removed_chunks"] = []
        return []

    effective_min = max(0, min(min_returned_docs, max_returned_docs))

    scored: list[tuple[int, Document, float]] = []
    invalid_docs: list[Document] = []
    for idx, doc in enumerate(documents):
        meta = doc.metadata or {}
        raw_score = meta.get(score_key)
        if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
            invalid_docs.append(doc)
            continue
        val = float(raw_score)
        if math.isnan(val) or math.isinf(val):
            invalid_docs.append(doc)
            continue
        scored.append((idx, doc, val))

    if not scored:
        if diagnostics is not None:
            diagnostics["filtering_strategy"] = "evidence_coverage"
            diagnostics["removed_chunks"] = [
                {
                    "chunk_id": (d.metadata or {}).get("chunk_id"),
                    "reason": "Other explicitly identified reason: missing or invalid reranker score",
                    "reranker_score": (d.metadata or {}).get(score_key),
                }
                for d in invalid_docs
            ]
        return []

    top_score = max(sc for _, _, sc in scored)
    if top_score < abstention_ceiling:
        if diagnostics is not None:
            diagnostics["filtering_strategy"] = "evidence_coverage"
            diagnostics["cutoff"] = abstention_ceiling
            diagnostics["removed_chunks"] = [
                {
                    "chunk_id": (d.metadata or {}).get("chunk_id"),
                    "reason": "Below adaptive threshold",
                    "reranker_score": sc,
                }
                for _, d, sc in scored
            ] + [
                {
                    "chunk_id": (d.metadata or {}).get("chunk_id"),
                    "reason": "Other explicitly identified reason: missing or invalid reranker score",
                    "reranker_score": (d.metadata or {}).get(score_key),
                }
                for d in invalid_docs
            ]
        return []

    query_terms = _content_tokens(query)
    doc_tokens_by_idx: dict[int, set[str]] = {}
    doc_evidence_terms: dict[int, set[str]] = {}
    for idx, doc, _ in scored:
        meta = doc.metadata or {}
        heading = str(meta.get("section_heading") or "")
        combined_text = f"{heading}\n{doc.page_content}" if heading else doc.page_content
        toks = _content_tokens(combined_text)
        doc_tokens_by_idx[idx] = toks
        doc_evidence_terms[idx] = toks & query_terms

    cutoff = max(min_floor, top_score * relative_ratio)
    selected_indices: list[int] = []
    selected_set: set[int] = set()
    redundant_indices: set[int] = set()
    covered_terms: set[str] = set()
    seen_sections: set[tuple[str, str]] = set()

    def _is_redundant(cand_idx: int, new_terms: set[str]) -> bool:
        if new_terms:
            return False
        cand_toks = doc_tokens_by_idx[cand_idx]
        for s_idx in selected_indices:
            if _jaccard_similarity(cand_toks, doc_tokens_by_idx[s_idx]) >= redundancy_threshold:
                return True
        return False

    # Pass 1: Retain primary high-scoring non-redundant chunks
    for idx, doc, sc in scored:
        if len(selected_indices) >= max_returned_docs:
            break
        if sc < cutoff:
            continue
        new_terms = doc_evidence_terms[idx] - covered_terms
        if _is_redundant(idx, new_terms):
            redundant_indices.add(idx)
            continue
        selected_indices.append(idx)
        selected_set.add(idx)
        covered_terms.update(doc_evidence_terms[idx])
        meta = doc.metadata or {}
        seen_sections.add((str(meta.get("file_name") or ""), str(meta.get("section_heading") or "")))

    # Pass 2: Recover complementary lower-scoring chunks covering uncovered query terms
    uncovered_terms = query_terms - covered_terms
    while uncovered_terms and len(selected_indices) < max_returned_docs:
        best_cand: tuple[tuple[int, int, float], int] | None = None
        for idx, doc, sc in scored:
            if idx in selected_set or sc < evidence_min_score:
                continue
            new_terms = doc_evidence_terms[idx] & uncovered_terms
            if not new_terms:
                continue
            if _is_redundant(idx, new_terms):
                redundant_indices.add(idx)
                continue
            meta = doc.metadata or {}
            sec_key = (str(meta.get("file_name") or ""), str(meta.get("section_heading") or ""))
            distinct_section = 1 if sec_key not in seen_sections else 0
            key = (len(new_terms), distinct_section, sc)
            if best_cand is None or key > best_cand[0]:
                best_cand = (key, idx)

        if best_cand is None:
            break

        chosen_idx = best_cand[1]
        selected_indices.append(chosen_idx)
        selected_set.add(chosen_idx)
        covered_terms.update(doc_evidence_terms[chosen_idx])
        uncovered_terms = query_terms - covered_terms
        chosen_meta = documents[chosen_idx].metadata or {}
        seen_sections.add((str(chosen_meta.get("file_name") or ""), str(chosen_meta.get("section_heading") or "")))

    # Pass 3: Respect minimum returned documents if top_score >= abstention_ceiling
    if len(selected_indices) < effective_min:
        for idx, _, sc in scored:
            if len(selected_indices) >= effective_min:
                break
            if idx not in selected_set and sc >= abstention_ceiling:
                selected_indices.append(idx)
                selected_set.add(idx)

    # Preserve original CrossEncoder ranking order
    selected_indices.sort()
    final_indices = selected_indices[:max_returned_docs]
    final_set = set(final_indices)

    if diagnostics is not None:
        removed: list[dict] = []
        for idx, doc, sc in scored:
            if idx in final_set:
                continue
            if idx in selected_set:
                reason = "Maximum document limit"
            elif idx in redundant_indices:
                reason = "Redundancy suppression"
            elif sc >= cutoff and len(selected_indices) >= max_returned_docs:
                reason = "Maximum document limit"
            else:
                reason = "Failed evidence coverage recovery"
            removed.append(
                {
                    "chunk_id": (doc.metadata or {}).get("chunk_id"),
                    "reason": reason,
                    "reranker_score": sc,
                }
            )
        for doc in invalid_docs:
            removed.append(
                {
                    "chunk_id": (doc.metadata or {}).get("chunk_id"),
                    "reason": "Other explicitly identified reason: missing or invalid reranker score",
                    "reranker_score": (doc.metadata or {}).get(score_key),
                }
            )
        diagnostics["filtering_strategy"] = "evidence_coverage"
        diagnostics["cutoff"] = cutoff
        diagnostics["removed_chunks"] = removed

    return [documents[idx] for idx in final_indices]


def redundancy_filter_documents(
    query: str,
    documents: list[Document],
    *,
    min_returned_docs: int = 1,
    max_returned_docs: int = 5,
    min_floor: float = 0.02,
    abstention_ceiling: float = 0.02,
    redundancy_threshold: float = 0.80,
    score_key: str = "reranker_score",
    diagnostics: dict | None = None,
) -> list[Document]:
    """
    Redundancy-aware selection (Experiment D):
    - Drops near-duplicate chunks (Jaccard >= redundancy_threshold with zero new query terms)
      regardless of whether they come from the same or different documents.
    - Does not drop chunks merely because they share a file_name.
    - Preserves original CrossEncoder ranking order and respects min/max limits.
    """
    if not documents or max_returned_docs <= 0:
        if diagnostics is not None:
            diagnostics["filtering_strategy"] = "redundancy"
            diagnostics["removed_chunks"] = []
        return []

    effective_min = max(0, min(min_returned_docs, max_returned_docs))

    scored: list[tuple[int, Document, float]] = []
    invalid_docs: list[Document] = []
    for idx, doc in enumerate(documents):
        meta = doc.metadata or {}
        raw_score = meta.get(score_key)
        if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
            invalid_docs.append(doc)
            continue
        val = float(raw_score)
        if math.isnan(val) or math.isinf(val):
            invalid_docs.append(doc)
            continue
        scored.append((idx, doc, val))

    if not scored:
        if diagnostics is not None:
            diagnostics["filtering_strategy"] = "redundancy"
            diagnostics["removed_chunks"] = [
                {
                    "chunk_id": (d.metadata or {}).get("chunk_id"),
                    "reason": "Other explicitly identified reason: missing or invalid reranker score",
                    "reranker_score": (d.metadata or {}).get(score_key),
                }
                for d in invalid_docs
            ]
        return []

    top_score = max(sc for _, _, sc in scored)
    if top_score < abstention_ceiling:
        if diagnostics is not None:
            diagnostics["filtering_strategy"] = "redundancy"
            diagnostics["removed_chunks"] = [
                {
                    "chunk_id": (d.metadata or {}).get("chunk_id"),
                    "reason": "Below adaptive threshold",
                    "reranker_score": sc,
                }
                for _, d, sc in scored
            ]
        return []

    query_terms = _content_tokens(query)
    doc_tokens = {
        idx: _content_tokens(
            f"{(doc.metadata or {}).get('section_heading') or ''}\n{doc.page_content}"
        )
        for idx, doc, _ in scored
    }
    selected_indices: list[int] = []
    selected_set: set[int] = set()
    redundant_indices: set[int] = set()
    covered_terms: set[str] = set()

    for idx, doc, sc in scored:
        if len(selected_indices) >= max_returned_docs:
            break
        if sc < min_floor and len(selected_indices) >= effective_min:
            continue
        doc_q_terms = doc_tokens[idx] & query_terms
        new_terms = doc_q_terms - covered_terms
        is_dup = False
        if not new_terms:
            for s_idx in selected_indices:
                if _jaccard_similarity(doc_tokens[idx], doc_tokens[s_idx]) >= redundancy_threshold:
                    is_dup = True
                    break
        if is_dup:
            redundant_indices.add(idx)
            continue
        selected_indices.append(idx)
        selected_set.add(idx)
        covered_terms.update(doc_q_terms)

    if len(selected_indices) < effective_min:
        for idx, _, sc in scored:
            if len(selected_indices) >= effective_min:
                break
            if idx not in selected_set and sc >= abstention_ceiling:
                selected_indices.append(idx)
                selected_set.add(idx)

    selected_indices.sort()
    final_indices = selected_indices[:max_returned_docs]
    final_set = set(final_indices)

    if diagnostics is not None:
        removed: list[dict] = []
        for idx, doc, sc in scored:
            if idx in final_set:
                continue
            if idx in redundant_indices:
                reason = "Redundancy suppression"
            elif sc >= min_floor and len(selected_indices) >= max_returned_docs:
                reason = "Maximum document limit"
            else:
                reason = "Below adaptive threshold"
            removed.append(
                {
                    "chunk_id": (doc.metadata or {}).get("chunk_id"),
                    "reason": reason,
                    "reranker_score": sc,
                }
            )
        for doc in invalid_docs:
            removed.append(
                {
                    "chunk_id": (doc.metadata or {}).get("chunk_id"),
                    "reason": "Other explicitly identified reason: missing or invalid reranker score",
                    "reranker_score": (doc.metadata or {}).get(score_key),
                }
            )
        diagnostics["filtering_strategy"] = "redundancy"
        diagnostics["removed_chunks"] = removed

    return [documents[idx] for idx in final_indices]
