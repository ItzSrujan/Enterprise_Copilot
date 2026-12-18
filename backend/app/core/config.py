from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import SecretStr, field_validator
class Settings(BaseSettings):
    """
    Application configuration loaded from environment variables.
    """
    embedding_provider: str = "huggingface"
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    embedding_dimension: int = 768
    embedding_device: str = "cpu"
    normalize_embeddings: bool = True
    database_url: str
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000"
    max_upload_size_mb: int = 10
    reranker_model: str = "BAAI/bge-reranker-base"
    reranker_device: str = "cpu"
    reranker_max_length: int = 512
    openrouter_api_key: SecretStr
    openrouter_model: str
    openrouter_max_tokens: int = 4096
    openrouter_temperature: float = 0.1
    openrouter_timeout: int = 60
    reranker_min_score: float | None = None

    @field_validator("reranker_min_score", mode="before")
    @classmethod
    def _empty_str_to_none(cls, value):
        if isinstance(value, str) and not value.strip():
            return None
        return value
    jwt_secret_key: SecretStr
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 30
    admin_invitation_code: SecretStr | None = None
    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr | None = None
    langsmith_project: str = "enterprise-knowledge-support-copilot"
    langsmith_endpoint: str = "https://api.smith.langchain.com"
    openrouter_input_price_per_million: float | None = None
    openrouter_output_price_per_million: float | None = None
    model_config = SettingsConfigDict(
        env_file = ".env",
        env_file_encoding = "utf-8",
        case_sensitive = False,
        extra = "ignore"
    )

settings = Settings()