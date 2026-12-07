from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from langchain_core.documents import Document

from backend.app.evaluation.evaluator import evaluate_rag_pipeline


def test_evaluate_rag_pipeline_rejects_invalid_retrieved_documents():
    mock_llm = MagicMock()
    with pytest.raises(ValueError, match="retrieved_documents must be a list"):
        evaluate_rag_pipeline(
            question="What is X?",
            answer="X is Y.",
            retrieved_documents="not-a-list",  # type: ignore[arg-type]
            relevant_chunk_ids=[1],
            llm=mock_llm,
        )

    with pytest.raises(ValueError, match="Document-like object"):
        evaluate_rag_pipeline(
            question="What is X?",
            answer="X is Y.",
            retrieved_documents=[None],
            relevant_chunk_ids=[1],
            llm=mock_llm,
        )


def test_evaluate_rag_pipeline_rejects_invalid_relevant_chunk_ids():
    mock_llm = MagicMock()
    docs = [Document(page_content="doc", metadata={"chunk_id": 1})]

    with pytest.raises(ValueError, match="relevant_chunk_ids must be a list"):
        evaluate_rag_pipeline(
            question="What is X?",
            answer="X is Y.",
            retrieved_documents=docs,
            relevant_chunk_ids=123,  # type: ignore[arg-type]
            llm=mock_llm,
        )

    for bad_id in [True, None, "", ["1"], {"id": 1}]:
        with pytest.raises(ValueError, match="relevant_chunk_ids"):
            evaluate_rag_pipeline(
                question="What is X?",
                answer="X is Y.",
                retrieved_documents=docs,
                relevant_chunk_ids=[bad_id],  # type: ignore[list-item]
                llm=mock_llm,
            )


def test_evaluate_rag_pipeline_rejects_invalid_grounding_result():
    mock_llm = MagicMock()
    docs = [Document(page_content="doc", metadata={"chunk_id": 1})]

    with pytest.raises(ValueError, match="grounding_result must be a dict"):
        evaluate_rag_pipeline(
            question="What is X?",
            answer="X is Y.",
            retrieved_documents=docs,
            relevant_chunk_ids=[1],
            llm=mock_llm,
            grounding_result="bad",  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError, match="Malformed claim entry"):
        evaluate_rag_pipeline(
            question="What is X?",
            answer="X is Y.",
            retrieved_documents=docs,
            relevant_chunk_ids=[1],
            llm=mock_llm,
            grounding_result={"claims": ["malformed"]},
        )


def test_evaluate_rag_pipeline_valid_execution():
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = SimpleNamespace(
        content='{"score": 0.95, "explanation": "Directly answers question."}'
    )
    docs = [Document(page_content="doc 1", metadata={"chunk_id": 10})]
    grounding = {"counts": {"supported": 1, "unsupported": 0, "uncertain": 0, "uncited": 0}}

    result = evaluate_rag_pipeline(
        question="What is X?",
        answer="X is Y [S1].",
        retrieved_documents=docs,
        relevant_chunk_ids=[10],
        llm=mock_llm,
        grounding_result=grounding,
    )

    assert result["retrieval"]["reciprocal_rank"] == 1.0
    assert "mrr" not in result["retrieval"]
    assert result["generation"]["faithfulness"] == 1.0
    assert result["generation"]["answer_relevance"] == 0.95
    assert result["details"]["grounding_status"] == "success"
