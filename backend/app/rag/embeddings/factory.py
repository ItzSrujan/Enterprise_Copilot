from langchain_core.embeddings import Embeddings

from backend.app.core.config import settings
from backend.app.rag.embeddings.huggingface import get_hf_embeddings
from backend.app.rag.embeddings.openrouter import get_openrouter_embeddings


def get_embeddings() -> Embeddings:
    """
    Return the configured embedding provider.
    """
    provider = settings.embedding_provider.strip().lower()

    if provider == "openrouter":
        return get_openrouter_embeddings()

    if provider == "huggingface":
        return get_hf_embeddings()

    raise ValueError(
        f"Unsupported embedding provider: {settings.embedding_provider}"
    )
