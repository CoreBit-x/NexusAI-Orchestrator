from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy import delete, desc, func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import DocumentChunk, TaskExecutionLog


class HybridChunkResult(BaseModel):
    """Typed DTO returned by native PostgreSQL Hybrid RRF search."""

    id: int
    source_filename: str
    chunk_index: int
    content: str
    dense_rank: int | None = None
    lexical_rank: int | None = None
    hybrid_score: float = Field(..., ge=0.0)


class ProfileSLAMetrics(BaseModel):
    """Typed DTO for FinOps and SLA percentile analytics."""

    profile_name: str
    model_used: str
    total_requests: int
    p50_latency_ms: float | None
    p95_latency_ms: float | None
    total_prompt_tokens: int
    total_completion_tokens: int
    estimated_cost_usd: float


class ExecutionLogRepository:
    """Repository for persisting and querying LLM execution telemetry and FinOps metrics."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def create_log(
        self,
        *,
        profile_name: str,
        input_text: str,
        structured_output: dict[str, Any],
        model_used: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_ms: float,
    ) -> TaskExecutionLog:
        record = TaskExecutionLog(
            profile_name=profile_name,
            input_text=input_text,
            structured_output=structured_output,
            model_used=model_used,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
        )
        self.session.add(record)
        await self.session.commit()
        await self.session.refresh(record)
        return record

    async def list_logs(
        self,
        profile_name: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> list[TaskExecutionLog]:
        stmt = select(TaskExecutionLog).order_by(desc(TaskExecutionLog.created_at)).limit(limit).offset(offset)
        if profile_name:
            stmt = stmt.where(TaskExecutionLog.profile_name == profile_name)

        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_by_id(self, log_id: int) -> TaskExecutionLog | None:
        stmt = select(TaskExecutionLog).where(TaskExecutionLog.id == log_id)
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_summary_stats(self) -> dict[str, Any]:
        """Compute aggregated FinOps metrics (total requests, tokens, avg latency) on the DB side."""
        stmt = select(
            func.count(TaskExecutionLog.id).label("total_requests"),
            func.coalesce(func.sum(TaskExecutionLog.prompt_tokens), 0).label("total_prompt_tokens"),
            func.coalesce(func.sum(TaskExecutionLog.completion_tokens), 0).label("total_completion_tokens"),
            func.coalesce(func.avg(TaskExecutionLog.latency_ms), 0.0).label("avg_latency_ms"),
        )
        row = (await self.session.execute(stmt)).one()
        total_prompt = int(row.total_prompt_tokens)
        total_completion = int(row.total_completion_tokens)

        return {
            "total_requests": int(row.total_requests),
            "total_prompt_tokens": total_prompt,
            "total_completion_tokens": total_completion,
            "total_tokens": total_prompt + total_completion,
            "avg_latency_ms": round(float(row.avg_latency_ms), 2),
        }

    async def get_profile_sla_metrics(
        self,
        days: int = 7,
        prompt_cost_per_1k: float = 0.001,
        completion_cost_per_1k: float = 0.003,
    ) -> list[ProfileSLAMetrics]:
        """Compute p50/p95 latency percentiles and FinOps spend per profile/model in PostgreSQL."""
        sql = text("""
            SELECT
                profile_name,
                model_used,
                COUNT(*) AS total_requests,
                ROUND(
                    (PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY latency_ms))::numeric,
                    1
                ) AS p50_latency_ms,
                ROUND(
                    (PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY latency_ms))::numeric,
                    1
                ) AS p95_latency_ms,
                COALESCE(SUM(prompt_tokens), 0) AS total_prompt_tokens,
                COALESCE(SUM(completion_tokens), 0) AS total_completion_tokens,
                ROUND(
                    COALESCE(
                        SUM(
                            (prompt_tokens * :prompt_rate / 1000.0) +
                            (completion_tokens * :completion_rate / 1000.0)
                        ),
                        0
                    )::numeric,
                    4
                ) AS estimated_cost_usd
            FROM task_execution_logs
            WHERE created_at >= NOW() - MAKE_INTERVAL(days => :days)
            GROUP BY profile_name, model_used
            ORDER BY total_requests DESC;
        """)

        result = await self.session.execute(
            sql,
            {
                "days": days,
                "prompt_rate": prompt_cost_per_1k,
                "completion_rate": completion_cost_per_1k,
            },
        )
        return [ProfileSLAMetrics.model_validate(dict(row._mapping)) for row in result.fetchall()]


class KnowledgeRepository:
    """Repository for managing indexed document chunks and vector embeddings."""

    def __init__(self, session: AsyncSession):
        self.session = session

    @property
    def is_postgres(self) -> bool:
        return bool(self.session.bind and self.session.bind.dialect.name == "postgresql")

    async def add_chunks_bulk(self, chunks: list[DocumentChunk]) -> int:
        if not chunks:
            return 0
        self.session.add_all(chunks)
        await self.session.commit()
        return len(chunks)

    async def get_all_chunks(self, source_filename: str | None = None) -> list[DocumentChunk]:
        stmt = select(DocumentChunk).order_by(DocumentChunk.source_filename, DocumentChunk.chunk_index)
        if source_filename:
            stmt = stmt.where(DocumentChunk.source_filename == source_filename)

        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def delete_by_filename(self, filename: str) -> int:
        stmt = delete(DocumentChunk).where(DocumentChunk.source_filename == filename)
        result = await self.session.execute(stmt)
        await self.session.commit()
        return int(result.rowcount or 0)

    async def list_sources(self) -> list[dict[str, Any]]:
        """List all indexed source files along with their chunk counts."""
        stmt = (
            select(
                DocumentChunk.source_filename,
                func.count(DocumentChunk.id).label("chunks_count"),
            )
            .group_by(DocumentChunk.source_filename)
            .order_by(DocumentChunk.source_filename)
        )
        rows = (await self.session.execute(stmt)).all()
        return [{"source_filename": row.source_filename, "chunks_count": int(row.chunks_count)} for row in rows]

    async def hybrid_search_postgres(
        self,
        *,
        query_text: str,
        query_embedding: list[float],
        top_k: int = 4,
        source_filename: str | None = None,
        dense_weight: float = 0.6,
        lexical_weight: float = 0.4,
        rrf_k: float = 60.0,
        statement_timeout_ms: int = 2000,
        hnsw_ef_search: int = 100,
    ) -> list[HybridChunkResult]:
        """
        Execute single-pass Dense (pgvector halfvec HNSW) + Sparse (EN/RU tsvector GIN)
        retrieval with Weighted Reciprocal Rank Fusion directly inside PostgreSQL.
        """
        await self.session.execute(text(f"SET LOCAL statement_timeout = '{int(statement_timeout_ms)}ms'"))
        await self.session.execute(text(f"SET LOCAL hnsw.ef_search = {int(hnsw_ef_search)}"))

        "[" + ",".join(f"{val:.6f}" for val in query_embedding) + "]"
        candidate_limit = max(top_k * 4, 20)

        sql = text("""
            WITH ts_queries AS (
                SELECT
                    websearch_to_tsquery('english', :query_text) ||
                    websearch_to_tsquery('russian', :query_text) AS q
            ),
            dense_candidates AS (
                SELECT
                    c.id,
                    c.source_filename,
                    c.chunk_index,
                    c.content,
                    ROW_NUMBER() OVER (
                        ORDER BY c.embedding <=> CAST(:embedding AS halfvec) ASC
                    ) AS dense_rank
                FROM document_chunks c
                WHERE (
                    CAST(:source_filename AS VARCHAR) IS NULL
                    OR c.source_filename = CAST(:source_filename AS VARCHAR)
                )
                ORDER BY c.embedding <=> CAST(:embedding AS halfvec) ASC
                LIMIT :candidate_limit
            ),
            lexical_candidates AS (
                SELECT
                    c.id,
                    c.source_filename,
                    c.chunk_index,
                    c.content,
                    ROW_NUMBER() OVER (
                        ORDER BY ts_rank_cd(c.search_vector, tsq.q, 32) DESC
                    ) AS lexical_rank
                FROM document_chunks c
                CROSS JOIN ts_queries tsq
                WHERE (
                    CAST(:source_filename AS VARCHAR) IS NULL
                    OR c.source_filename = CAST(:source_filename AS VARCHAR)
                )
                  AND c.search_vector @@ tsq.q
                ORDER BY ts_rank_cd(c.search_vector, tsq.q, 32) DESC
                LIMIT :candidate_limit
            )
            SELECT
                COALESCE(d.id, l.id) AS id,
                COALESCE(d.source_filename, l.source_filename) AS source_filename,
                COALESCE(d.chunk_index, l.chunk_index) AS chunk_index,
                COALESCE(d.content, l.content) AS content,
                d.dense_rank,
                l.lexical_rank,
                ROUND((
                    COALESCE(CAST(:dense_weight AS NUMERIC) / (CAST(:rrf_k AS NUMERIC) + d.dense_rank), 0.0) +
                    COALESCE(CAST(:lexical_weight AS NUMERIC) / (CAST(:rrf_k AS NUMERIC) + l.lexical_rank), 0.0)
                ), 6) AS hybrid_score
            FROM dense_candidates d
            FULL OUTER JOIN lexical_candidates l ON d.id = l.id
            ORDER BY hybrid_score DESC
            LIMIT :top_k
        """)

        result = await self.session.execute(
            sql,
            {
                "query_text": query_text,
                "embedding": query_embedding,
                "source_filename": source_filename,
                "candidate_limit": candidate_limit,
                "dense_weight": dense_weight,
                "lexical_weight": lexical_weight,
                "rrf_k": rrf_k,
                "top_k": top_k,
            },
        )

        return [HybridChunkResult.model_validate(dict(row._mapping)) for row in result.fetchall()]


