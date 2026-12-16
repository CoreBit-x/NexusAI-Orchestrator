from datetime import UTC, datetime
from typing import Any

from pgvector.sqlalchemy import HALFVEC
from sqlalchemy import DDL, JSON, DateTime, Float, Index, Integer, String, Text, event
from sqlalchemy.orm import Mapped, mapped_column

from app.core.config import FieldLimits
from app.db.session import Base


class TaskExecutionLog(Base):
    """Audit, telemetry, and FinOps log storing every LLM execution, token usage, and latency."""

    __tablename__ = "task_execution_logs"
    __table_args__ = (
        Index("ix_task_logs_profile_created", "profile_name", "created_at"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    profile_name: Mapped[str] = mapped_column(String(FieldLimits.PROFILE_NAME_MAX_LEN), index=True, nullable=False)
    input_text: Mapped[str] = mapped_column(Text, nullable=False)
    structured_output: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)

    # Observability & FinOps metrics
    model_used: Mapped[str] = mapped_column(String(FieldLimits.MODEL_NAME_MAX_LEN), nullable=False)
    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    completion_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC), index=True
    )


class DocumentChunk(Base):
    """Knowledge base chunk storing text, source metadata, and dense embedding vector for Hybrid RAG."""

    __tablename__ = "document_chunks"
    __table_args__ = (
        Index("ix_document_chunks_source_chunk_idx", "source_filename", "chunk_index"),
        Index(
            "ix_document_chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "halfvec_cosine_ops"},
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    source_filename: Mapped[str] = mapped_column(String(FieldLimits.FILENAME_MAX_LEN), index=True, nullable=False)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)

    embedding: Mapped[list[float]] = mapped_column(
        JSON().with_variant(HALFVEC(384), "postgresql"),
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )


# Автоматически создаём вычисляемую колонку tsvector (EN + RU) и GIN-индекс только для PostgreSQL
# asyncpg требует выполнять каждую DDL-команду отдельным запросом
for _ddl_sql in (
    "ALTER TABLE document_chunks DROP COLUMN IF EXISTS search_vector",
    """
    ALTER TABLE document_chunks ADD COLUMN search_vector tsvector GENERATED ALWAYS AS (
        setweight(to_tsvector('english', coalesce(content, '')), 'A') ||
        setweight(to_tsvector('russian', coalesce(content, '')), 'A')
    ) STORED
    """,
    """
    CREATE INDEX IF NOT EXISTS ix_document_chunks_search_vector
        ON document_chunks USING GIN (search_vector)
    """,
):
    event.listen(
        DocumentChunk.__table__,
        "after_create",
        DDL(_ddl_sql).execute_if(dialect="postgresql"),
    )
