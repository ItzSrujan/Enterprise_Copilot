from backend.app.evaluation.retrieval_eval import evaluate_retrieval
from backend.app.evaluation.generation_eval import (
    evaluate_generation,
    validate_grounding_result,
)
from backend.app.observability.langsmith import log_evaluation_to_langsmith


def evaluate_rag_pipeline(
    question: str,
    answer: str,
    retrieved_documents: list,
    relevant_chunk_ids: list[int],
    llm,
    grounding_result: dict | None = None,
    run_id: str | None = None,
) -> dict:
    # Evaluate the complete RAG pipeline.
    # Combines:
    # 1. Retrieval evaluation
    # 2. Generation evaluation

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("Generated answer cannot be empty.")

    if not isinstance(retrieved_documents, list):
        raise ValueError(
            f"retrieved_documents must be a list, got {type(retrieved_documents).__name__}."
        )
    for idx, doc in enumerate(retrieved_documents):
        if doc is None or not hasattr(doc, "metadata"):
            raise ValueError(
                f"retrieved_documents[{idx}] must be a Document-like object with metadata."
            )

    if not isinstance(relevant_chunk_ids, list):
        raise ValueError(
            f"relevant_chunk_ids must be a list, got {type(relevant_chunk_ids).__name__}."
        )
    for idx, cid in enumerate(relevant_chunk_ids):
        if isinstance(cid, bool) or not isinstance(cid, (int, str)) or (isinstance(cid, str) and not cid.strip()):
            raise ValueError(
                f"relevant_chunk_ids[{idx}] must be a valid int or non-empty str, got {cid!r}."
            )

    if grounding_result is not None:
        validate_grounding_result(grounding_result)

    retrieval_results = evaluate_retrieval(
        retrieved_documents=retrieved_documents,
        relevant_chunk_ids=relevant_chunk_ids,
    )

    generation_results = evaluate_generation(
        question=question,
        answer=answer,
        documents=retrieved_documents,
        llm=llm,
        grounding_result=grounding_result,
    )

    result = {
        "question": question,
        "retrieval": retrieval_results,
        "generation": generation_results["metrics"],
        "details": generation_results["details"],
    }

    if run_id:
        log_evaluation_to_langsmith(run_id, result)

    return result
