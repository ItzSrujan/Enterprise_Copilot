import math
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings

from backend.app.core.config import settings


def _normalize_vector(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm <= 0.0:
        raise ValueError("Embedding vector has zero norm and cannot be normalized.")
    if abs(norm - 1.0) < 1e-4:
        return vec
    return [x / norm for x in vec]


class OpenRouterEmbeddings(Embeddings):
    """LangChain Embeddings wrapper backed by OpenRouter's OpenAI-compatible embeddings API."""

    def __init__(self) -> None:
        api_key = settings.openrouter_api_key.get_secret_value()
        if not api_key.strip():
            raise ValueError("OPENROUTER_API_KEY must not be empty.")

        self.model = settings.embedding_model
        self.expected_dimension = settings.embedding_dimension
        self.normalize = settings.normalize_embeddings
        self._client = OpenAIEmbeddings(
            model=self.model,
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1",
            timeout=settings.openrouter_timeout,
            max_retries=2,
            check_embedding_ctx_length=False,
        )

    def _validate_and_format(self, vector: list[float]) -> list[float]:
        if not isinstance(vector, list) or not vector:
            raise ValueError("OpenRouter returned an empty or malformed embedding vector.")
        if len(vector) != self.expected_dimension:
            raise ValueError(
                f"Embedding dimension mismatch for model '{self.model}': "
                f"expected {self.expected_dimension}, got {len(vector)}."
            )
        floats = [float(x) for x in vector]
        return _normalize_vector(floats) if self.normalize else floats

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            vectors = self._client.embed_documents(texts)
        except Exception as exc:
            raise RuntimeError(
                f"OpenRouter batch embedding failed for model '{self.model}': {type(exc).__name__}"
            ) from exc

        if not isinstance(vectors, list) or len(vectors) != len(texts):
            raise ValueError(
                f"OpenRouter returned {len(vectors) if isinstance(vectors, list) else 'invalid'} "
                f"embeddings for {len(texts)} inputs."
            )
        return [self._validate_and_format(vec) for vec in vectors]

    def embed_query(self, text: str) -> list[float]:
        try:
            vector = self._client.embed_query(text)
        except Exception as exc:
            raise RuntimeError(
                f"OpenRouter query embedding failed for model '{self.model}': {type(exc).__name__}"
            ) from exc
        return self._validate_and_format(vector)


def get_openrouter_embeddings() -> OpenRouterEmbeddings:
    """Create the configured OpenRouter embedding model."""
    return OpenRouterEmbeddings()
