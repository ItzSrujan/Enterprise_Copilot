from pydantic_settings import BaseSettings, SettingsConfigDict


class RAGConfig(BaseSettings):
    """
    Centralized retrieval, query processing, fusion, reranking, and guardrail settings.
    Kept separate from application/infrastructure settings in backend.app.core.config.
    """

    # Candidate & output counts
    retrieval_top_k: int = 5
    vector_candidate_k: int = 20
    bm25_candidate_k: int = 20
    ticket_candidate_k: int = 10

    # Reciprocal Rank Fusion (RRF)
    rrf_k: int = 60
    rrf_vector_weight: float = 1.0
    rrf_bm25_weight: float = 1.0
    rrf_ticket_weight: float = 0.85

    # Retrieval feature toggles
    enable_vector_search: bool = True
    enable_bm25: bool = True
    enable_ticket_retrieval: bool = True
    enable_reranking: bool = True

    # Query processing & expansion
    enable_query_expansion: bool = True
    enable_llm_query_expansion: bool = True
    query_expansion_model: str | None = "scaledown/toolcall-fast:free"
    query_expansion_max_tokens: int = 256
    query_expansion_temperature: float = 0.2
    complex_query_min_words: int = 12
    max_expanded_queries: int = 3
    query_history_window: int = 6

    # Reranker & relevance thresholding
    reranker_batch_size: int = 16
    reranker_show_progress_bar: bool = False
    reranker_min_score: float | None = None
    reranker_soft_floor: float | None = None
    min_relevant_docs: int = 0

    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


rag_config = RAGConfig()
