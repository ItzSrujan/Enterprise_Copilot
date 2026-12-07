from unittest.mock import MagicMock, patch

from backend.app.observability.langsmith import log_evaluation_to_langsmith


def test_reciprocal_rank_logged_and_mrr_not_used():
    mock_client = MagicMock()
    eval_result = {
        "retrieval": {
            "precision": 0.5,
            "recall": 1.0,
            "f1_score": 0.6667,
            "reciprocal_rank": 0.5,
            # Even if a legacy 'mrr' key were present, it must NOT be used for single-query feedback
            "mrr": 0.99,
        },
        "generation": {
            "faithfulness": 1.0,
            "answer_relevance": 0.9,
            "hallucination_rate": 0.0,
            "uncertain_rate": 0.0,
            "uncited_rate": 0.0,
            "citation_accuracy": 1.0,
        },
    }

    with patch("langsmith.Client", return_value=mock_client), \
         patch("backend.app.observability.langsmith.settings") as mock_settings:
        mock_settings.langsmith_tracing = True
        mock_settings.langsmith_api_key = MagicMock()
        mock_settings.langsmith_project = "test-project"

        success = log_evaluation_to_langsmith("run-abc", eval_result)

    assert success is True
    logged = {
        call.kwargs["key"]: call.kwargs["score"]
        for call in mock_client.create_feedback.call_args_list
    }
    assert "reciprocal_rank" in logged
    assert logged["reciprocal_rank"] == 0.5
    assert "mrr" not in logged

    for call in mock_client.create_feedback.call_args_list:
        assert call.kwargs["run_id"] == "run-abc"
        assert call.kwargs["source_info"] == {"source": "rag_evaluator"}


def test_none_metrics_are_skipped():
    mock_client = MagicMock()
    eval_result = {
        "retrieval": {
            "precision": 1.0,
            "recall": None,
            "f1_score": None,
            "reciprocal_rank": 1.0,
        },
        "generation": {
            "faithfulness": None,
            "answer_relevance": None,
            "hallucination_rate": None,
            "uncertain_rate": None,
            "uncited_rate": None,
            "citation_accuracy": None,
        },
    }

    with patch("langsmith.Client", return_value=mock_client), \
         patch("backend.app.observability.langsmith.settings") as mock_settings:
        mock_settings.langsmith_tracing = True
        mock_settings.langsmith_api_key = MagicMock()
        mock_settings.langsmith_project = "test-project"

        success = log_evaluation_to_langsmith("run-none-skip", eval_result)

    assert success is True
    assert mock_client.create_feedback.call_count == 2
    logged_keys = {call.kwargs["key"] for call in mock_client.create_feedback.call_args_list}
    assert logged_keys == {"precision_at_k", "reciprocal_rank"}


def test_no_available_metrics_returns_false_and_logs_warning(caplog):
    mock_client = MagicMock()
    eval_result = {
        "retrieval": {},
        "generation": {
            "faithfulness": None,
            "answer_relevance": None,
        },
    }

    with patch("langsmith.Client", return_value=mock_client), \
         patch("backend.app.observability.langsmith.settings") as mock_settings:
        mock_settings.langsmith_tracing = True
        mock_settings.langsmith_api_key = MagicMock()
        mock_settings.langsmith_project = "test-project"

        success = log_evaluation_to_langsmith("run-empty", eval_result)

    assert success is False
    mock_client.create_feedback.assert_not_called()
    assert any("No evaluation metrics available" in rec.message for rec in caplog.records)


def test_feedback_submission_failure_handled_gracefully(caplog):
    mock_client = MagicMock()
    mock_client.create_feedback.side_effect = RuntimeError("LangSmith API error")
    eval_result = {
        "retrieval": {"precision": 1.0, "reciprocal_rank": 1.0},
        "generation": {},
    }

    with patch("langsmith.Client", return_value=mock_client), \
         patch("backend.app.observability.langsmith.settings") as mock_settings:
        mock_settings.langsmith_tracing = True
        mock_settings.langsmith_api_key = MagicMock()
        mock_settings.langsmith_project = "test-project"

        success = log_evaluation_to_langsmith("run-fail", eval_result)

    assert success is False
    assert any("Failed to log evaluation feedback to LangSmith" in rec.message for rec in caplog.records)
