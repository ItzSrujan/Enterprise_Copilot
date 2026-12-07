import logging, os

from backend.app.core.config import settings

logger = logging.getLogger(__name__)

def initialize_langsmith() -> bool:
    """
    Configure LangSmith tracing using application settings.

    Returns:
        True if tracing is configured, otherwise False.
    """
    
    if not settings.langsmith_tracing:
        os.environ["LANGSMITH_TRACING"] = "false"
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
        logger.info("Langsmith tracing is disabled")
        return False
    
    if not settings.langsmith_api_key:
        logger.warning("Langsmith tracing requested but API key is missing")
        os.environ["LANGSMITH_TRACING"] = "false"
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
        return False
    
    # Configure environment variables used by LangSmith and LangChain tracing.
    api_key = settings.langsmith_api_key.get_secret_value()
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_API_KEY"] = api_key
    os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
    os.environ["LANGSMITH_ENDPOINT"] = settings.langsmith_endpoint

    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_API_KEY"] = api_key
    os.environ["LANGCHAIN_PROJECT"] = settings.langsmith_project
    os.environ["LANGCHAIN_ENDPOINT"] = settings.langsmith_endpoint

    logger.info(
        "LangSmith tracing configured for project: %s",
        settings.langsmith_project,
    )

    return True


def log_evaluation_to_langsmith(
    run_id: str | None,
    evaluation_result: dict,
) -> bool:
    """
    Log evaluation metrics to LangSmith as run feedback.

    Records:
    - precision_at_k
    - recall_at_k
    - reciprocal_rank
    - f1_score
    - faithfulness
    - answer_relevance
    - hallucination
    - uncertain_rate
    - uncited_rate
    - citation_accuracy
    """
    if not run_id:
        return False

    if not settings.langsmith_tracing or not settings.langsmith_api_key:
        return False

    try:
        from langsmith import Client

        client = Client()
        retrieval = evaluation_result.get("retrieval", {})
        generation = evaluation_result.get("generation", {})

        feedback_metrics = {
            "precision_at_k": retrieval.get("precision"),
            "recall_at_k": retrieval.get("recall"),
            "reciprocal_rank": retrieval.get("reciprocal_rank"),
            "f1_score": retrieval.get("f1_score"),
            "faithfulness": generation.get("faithfulness"),
            "answer_relevance": generation.get("answer_relevance"),
            "hallucination": generation.get("hallucination_rate"),
            "uncertain_rate": generation.get("uncertain_rate"),
            "uncited_rate": generation.get("uncited_rate"),
            "citation_accuracy": generation.get("citation_accuracy"),
        }

        submitted_count = 0
        for key, score in feedback_metrics.items():
            if score is not None:
                client.create_feedback(
                    run_id=run_id,
                    key=key,
                    score=float(score),
                    project_name=settings.langsmith_project,
                    source_info={"source": "rag_evaluator"},
                )
                submitted_count += 1

        if submitted_count == 0:
            logger.warning(
                "No evaluation metrics available to log to LangSmith for run %s",
                run_id,
            )
            return False

        logger.info(
            "Logged %d evaluation feedback metric(s) to LangSmith for run %s",
            submitted_count,
            run_id,
        )
        return True

    except Exception as exc:
        logger.warning(
            "Failed to log evaluation feedback to LangSmith for run %s: %s",
            run_id,
            exc,
        )
        return False