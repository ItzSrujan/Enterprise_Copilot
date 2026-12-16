from functools import lru_cache
from langchain_huggingface import HuggingFaceEmbeddings
from backend.app.core.config import settings


@lru_cache(maxsize=2)
def _load_hf_embeddings(
    model_name: str,
    device: str,
    normalize_embeddings: bool,
) -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": normalize_embeddings},
    )


def get_hf_embeddings() -> HuggingFaceEmbeddings:
    """
    Return the cached Hugging Face embedding model for the configured settings.
    """
    return _load_hf_embeddings(
        settings.embedding_model,
        settings.embedding_device,
        settings.normalize_embeddings,
    )