from typing import Any

from sqlalchemy import delete, desc, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import DocumentChunk, TaskExecutionLog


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


class KnowledgeRepository:
    """Repository for managing indexed document chunks and vector embeddings."""

    def __init__(self, session: AsyncSession):
        self.session = session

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
