from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from backend.app.observability.cost_tracker import CostTrackingCallback
from backend.app.rag.embeddings.factory import get_embeddings
from backend.app.rag.embeddings.openrouter import OpenRouterEmbeddings


def test_openrouter_embeddings_single_and_batch_validation_and_normalization():
    raw_vec = [3.0, 4.0] + [0.0] * 2046  # norm = 5.0 -> normalized = [0.6, 0.8, 0, ...]
    mock_client = MagicMock()
    mock_client.embed_query.return_value = list(raw_vec)
    mock_client.embed_documents.return_value = [list(raw_vec), list(raw_vec)]

    with patch("backend.app.rag.embeddings.openrouter.OpenAIEmbeddings", return_value=mock_client), \
         patch("backend.app.rag.embeddings.openrouter.settings") as mock_settings:
        mock_settings.openrouter_api_key.get_secret_value.return_value = "test-key"
        mock_settings.embedding_model = "nvidia/nemotron-3.5-embed-1b:free"
        mock_settings.embedding_dimension = 2048
        mock_settings.normalize_embeddings = True
        mock_settings.openrouter_timeout = 60

        emb = OpenRouterEmbeddings()
        q_vec = emb.embed_query("test query")
        d_vecs = emb.embed_documents(["doc 1", "doc 2"])

    assert len(q_vec) == 2048
    assert round(sum(x * x for x in q_vec), 6) == 1.0
    assert abs(q_vec[0] - 0.6) < 1e-6
    assert abs(q_vec[1] - 0.8) < 1e-6
    assert len(d_vecs) == 2
    assert all(len(v) == 2048 for v in d_vecs)


def test_openrouter_embeddings_rejects_wrong_dimension():
    mock_client = MagicMock()
    mock_client.embed_query.return_value = [0.1] * 384  # mismatch with 2048

    with patch("backend.app.rag.embeddings.openrouter.OpenAIEmbeddings", return_value=mock_client), \
         patch("backend.app.rag.embeddings.openrouter.settings") as mock_settings:
        mock_settings.openrouter_api_key.get_secret_value.return_value = "test-key"
        mock_settings.embedding_model = "nvidia/nemotron-3.5-embed-1b:free"
        mock_settings.embedding_dimension = 2048
        mock_settings.normalize_embeddings = True
        mock_settings.openrouter_timeout = 60

        emb = OpenRouterEmbeddings()
        with pytest.raises(ValueError, match="Embedding dimension mismatch"):
            emb.embed_query("test")


def test_openrouter_embeddings_wraps_provider_errors_without_exposing_secret():
    mock_client = MagicMock()
    mock_client.embed_query.side_effect = RuntimeError("429 Rate limit exceeded")

    with patch("backend.app.rag.embeddings.openrouter.OpenAIEmbeddings", return_value=mock_client), \
         patch("backend.app.rag.embeddings.openrouter.settings") as mock_settings:
        mock_settings.openrouter_api_key.get_secret_value.return_value = "super-secret-api-key"
        mock_settings.embedding_model = "nvidia/nemotron-3.5-embed-1b:free"
        mock_settings.embedding_dimension = 2048
        mock_settings.normalize_embeddings = True
        mock_settings.openrouter_timeout = 60

        emb = OpenRouterEmbeddings()
        with pytest.raises(RuntimeError, match="OpenRouter query embedding failed") as exc_info:
            emb.embed_query("test")
        assert "super-secret-api-key" not in str(exc_info.value)


def test_factory_dispatches_openrouter_provider():
    with patch("backend.app.rag.embeddings.factory.settings") as mock_settings, \
         patch("backend.app.rag.embeddings.factory.get_openrouter_embeddings") as mock_or:
        mock_settings.embedding_provider = "openrouter"
        mock_or.return_value = SimpleNamespace(model="nvidia/nemotron-3.5-embed-1b:free")
        res = get_embeddings()
        assert res.model == "nvidia/nemotron-3.5-embed-1b:free"


def test_cost_tracker_deduplicates_concatenated_streamed_model_name():
    msg = AIMessage(
        content="ok",
        response_metadata={
            "model_name": "nvidia/nemotron-3-ultra-550b-a55b:freenvidia/nemotron-3-ultra-550b-a55b:free"
        },
    )
    llm_result = LLMResult(generations=[[ChatGeneration(message=msg)]])
    assert CostTrackingCallback.extract_model(llm_result) == "nvidia/nemotron-3-ultra-550b-a55b:free"
