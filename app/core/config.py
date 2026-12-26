from typing import Literal

from pydantic import Field, computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict


class FieldLimits:
    """Single source of truth for database column sizes and Pydantic field constraints."""

    # Database & Telemetry limits
    PROFILE_NAME_MAX_LEN: int = 64
    MODEL_NAME_MAX_LEN: int = 500
    FILENAME_MAX_LEN: int = 255

    # API Request limits
    ANALYZE_TEXT_MIN_LEN: int = 5
    ANALYZE_TEXT_MAX_LEN: int = 30_000
    RAG_QUESTION_MIN_LEN: int = 3
    RAG_QUESTION_MAX_LEN: int = 2_000

    # Domain Structured Output limits
    FINANCE_SUMMARY_MAX_LEN: int = 300
    LEGAL_RECOMMENDATIONS_MAX_LEN: int = 400
    SUPPORT_ACTION_PLAN_MAX_LEN: int = 300
    UNIVERSAL_SUMMARY_MAX_LEN: int = 350


class Settings(BaseSettings):
    """Centralized platform configuration loaded from environment variables and .env file."""

    # General application settings
    app_name: str = "NexusAI Orchestrator"
    app_version: str = "2.0.0"
    environment: Literal["dev", "prod", "test"] = "dev"
    debug: bool = True

    # Security & rate limiting
    api_auth_enabled: bool = False
    api_secret_key: str = "nexus-secret-dev-key"
    rate_limit_requests: int = Field(default=30, ge=1)
    rate_limit_window_sec: int = Field(default=60, ge=1)

    # LLM provider (local llama.cpp / vLLM or cloud OpenAI-compatible API)
    llm_base_url: str = "http://127.0.0.1:8865/v1"
    llm_api_key: str = "not-needed"
    llm_model_name: str = "auto"
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_max_retries: int = Field(default=3, ge=1)
    llm_timeout_sec: float = Field(default=180.0, gt=0.0)

    # Embeddings provider (local HuggingFace model vs. remote OpenAI-compatible API)
    embedding_provider: Literal["local", "api"] = "local"
    local_embedding_model: str = "intfloat/multilingual-e5-small"
    api_embedding_base_url: str = "http://127.0.0.1:8865/v1"
    api_embedding_api_key: str = "not-needed"
    api_embedding_model: str = "nomic-embed-text"

    # RAG chunking & hybrid retrieval parameters
    rag_chunk_size: int = Field(default=500, ge=50)
    rag_chunk_overlap: int = Field(default=100, ge=0)
    rag_top_k: int = Field(default=4, ge=1, le=50)
    rag_vector_weight: float = Field(default=0.6, ge=0.0, le=1.0)

    # Database backend (SQLite for local dev, PostgreSQL for Docker/Prod)
    db_backend: Literal["sqlite", "postgres"] = "sqlite"
    sqlite_path: str = "./nexus_storage.db"

    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_user: str = "nexus"
    postgres_password: str = "nexus_pass"
    postgres_db: str = "nexus_db"

    # Openspec
    openspec_dir: str = "/app/openspec"

    @computed_field
    @property
    def database_url(self) -> str:
        """Build the async SQLAlchemy connection URI for the configured database backend."""
        if self.db_backend == "postgres":
            return (
                f"postgresql+asyncpg://{self.postgres_user}:{self.postgres_password}"
                f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
            )
        return f"sqlite+aiosqlite:///{self.sqlite_path}"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


settings = Settings()
