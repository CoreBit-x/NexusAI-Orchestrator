from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Query, status

from app.core.config import settings
from app.core.security import verify_access_and_rate_limit
from app.db.repositories import ExecutionLogRepository
from app.db.session import SessionDep
from app.domain.schemas import (
    ExecutionLogItem,
    FinOpsStatsResponse,
    ProfileSLAMetricsResponse,
)

router = APIRouter(
    prefix="/telemetry",
    tags=["Observability & FinOps"],
    dependencies=[Depends(verify_access_and_rate_limit)],
)


def get_log_repository(session: SessionDep) -> ExecutionLogRepository:
    """Provides the repository instance for LLM execution logs."""
    return ExecutionLogRepository(session)


LogRepoDep = Annotated[ExecutionLogRepository, Depends(get_log_repository)]


@router.get(
    "/stats",
    response_model=FinOpsStatsResponse,
    summary="Get aggregated token usage and latency statistics (FinOps)",
)
async def get_finops_stats(repo: LogRepoDep) -> FinOpsStatsResponse:
    stats = await repo.get_summary_stats()
    return FinOpsStatsResponse(**stats)


@router.get(
    "/sla-analytics",
    response_model=list[ProfileSLAMetricsResponse],
    summary="Get per-profile SLA latency percentiles (p50/p95) and FinOps token spend",
)
async def get_profile_sla_analytics(
    repo: LogRepoDep,
    days: Annotated[
        int,
        Query(ge=1, le=90, description="Lookback aggregation window in days"),
    ] = 7,
) -> list[ProfileSLAMetricsResponse]:
    if settings.db_backend != "postgres":
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail="SLA percentile analytics (PERCENTILE_CONT) requires db_backend='postgres'.",
        )

    metrics = await repo.get_profile_sla_metrics(days=days)
    return [ProfileSLAMetricsResponse.model_validate(m.model_dump()) for m in metrics]


@router.get(
    "/logs",
    response_model=list[ExecutionLogItem],
    summary="List paginated LLM execution logs with optional profile filtering",
)
async def get_execution_logs(
    repo: LogRepoDep,
    profile: Annotated[
        str | None,
        Query(min_length=1, max_length=64, description="Filter logs by analysis profile name"),
    ] = None,
    limit: Annotated[int, Query(ge=1, le=100, description="Maximum number of records to return")] = 20,
    offset: Annotated[int, Query(ge=0, description="Number of records to skip")] = 0,
) -> list[ExecutionLogItem]:
    records = await repo.list_logs(profile_name=profile, limit=limit, offset=offset)
    return [ExecutionLogItem.model_validate(r) for r in records]


@router.get(
    "/logs/{log_id}",
    response_model=ExecutionLogItem,
    summary="Get detailed execution log entry by ID",
)
async def get_execution_log_by_id(
    log_id: Annotated[int, Path(ge=1, description="Execution log record ID")],
    repo: LogRepoDep,
) -> ExecutionLogItem:
    record = await repo.get_by_id(log_id)
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Execution log with ID={log_id} not found.",
        )
    return ExecutionLogItem.model_validate(record)
