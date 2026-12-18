from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class RAGConfig(BaseSettings):
    """
    Centralized retrieval, query processing, fusion, reranking, and guardrail settings.
    Kept separate from application/infrastructure settings in backend.app.core.config.
    """

    # Candidate & output counts
    retrieval_top_k: int = 5
    min_returned_docs: int = 1
    max_returned_docs: int = 5
    vector_candidate_k: int = 20
    bm25_candidate_k: int = 20
    ticket_candidate_k: int = 10

    # Reciprocal Rank Fusion (RRF)
    rrf_k: int = 60
    rrf_top_n: int = 20
    rrf_vector_weight: float = 1.0
    rrf_bm25_weight: float = 1.0
    rrf_ticket_weight: float = 0.85

    # Retrieval feature toggles
    enable_vector_search: bool = True
    enable_bm25: bool = True
    enable_ticket_retrieval: bool = True
    enable_reranking: bool = True

    # Query processing & expansion (disabled by default; enable_query_decomposition is opt-in)
    enable_query_expansion: bool = False
    enable_llm_query_expansion: bool = False
    enable_query_decomposition: bool = False
    query_expansion_model: str | None = "scaledown/toolcall-fast:free"
    query_expansion_max_tokens: int = 256
    query_expansion_temperature: float = 0.2
    complex_query_min_words: int = 12
    max_expanded_queries: int = 3
    query_history_window: int = 6

    # Reranker & relevance thresholding
    reranker_batch_size: int = 16
    reranker_use_fp16: bool = True
    reranker_min_vram_mb: int = 1800
    reranker_show_progress_bar: bool = False
    enable_reranker_context_enrichment: bool = False
    reranker_min_score: float | None = None
    reranker_soft_floor: float | None = None
    min_relevant_docs: int = 0
    enable_mmr: bool = False
    mmr_lambda: float = 0.75

    # Adaptive, Evidence Coverage-Aware & Redundancy filtering (disabled by default until validated).
    # Precedence: enable_evidence_coverage_filtering > enable_adaptive_filtering > enable_redundancy_filtering > reranker_min_score.
    enable_adaptive_filtering: bool = False
    enable_evidence_coverage_filtering: bool = False
    enable_redundancy_filtering: bool = False
    adaptive_min_floor: float = 0.05
    adaptive_score_ratio: float = 0.25
    adaptive_strong_score_floor: float = 0.35
    adaptive_drop_ratio: float = 0.20
    adaptive_abstention_ceiling: float = 0.02
    evidence_recovery_min_score: float = 0.005
    evidence_redundancy_threshold: float = 0.80

    @field_validator("reranker_min_score", "reranker_soft_floor", mode="before")
    @classmethod
    def _empty_str_to_none(cls, value):
        if isinstance(value, str) and not value.strip():
            return None
        return value

    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


rag_config = RAGConfig()
