import json
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, Request, Response, status
from fastapi.responses import StreamingResponse

from app.core.security import verify_access_and_rate_limit
from app.db.repositories import ExecutionLogRepository
from app.db.session import get_db_session
from app.domain.profiles import profile_registry
from app.domain.schemas import ProfileInfoItem, UniversalAnalyzeRequest, UniversalAnalyzeResponse
from app.services.llm_provider import LLMOrchestrator

router = APIRouter(
    prefix="/analyze",
    tags=["AI Orchestration & Analysis"],
    dependencies=[Depends(verify_access_and_rate_limit)],
)

_llm_orchestrator = LLMOrchestrator()


def get_llm_orchestrator() -> LLMOrchestrator:
    """Provides the singleton LLMOrchestrator instance (overridable in tests)."""
    return _llm_orchestrator


LLMOrchestratorDep = Annotated[LLMOrchestrator, Depends(get_llm_orchestrator)]


@router.get(
    "/profiles",
    response_model=list[ProfileInfoItem],
    summary="List all available analysis profiles",
)
async def list_available_profiles() -> list[dict[str, Any]]:
    return profile_registry.list_all()


@router.post(
    "",
    response_model=UniversalAnalyzeResponse,
    summary="Run structured AI analysis using the selected profile",
)
async def analyze_text(
    payload: UniversalAnalyzeRequest,
    request: Request,
    response: Response,
    llm: LLMOrchestratorDep,
) -> UniversalAnalyzeResponse:
    profile = profile_registry.get(payload.profile)
    result_dict, telemetry = await llm.execute_structured_task(
        raw_text=payload.text,
        profile=profile,
        custom_json_schema=payload.custom_json_schema,
    )

    if not payload.save_to_db:
        response.status_code = status.HTTP_200_OK
        return UniversalAnalyzeResponse(
            id=None,
            profile=profile.name,
            result=result_dict,
            telemetry=telemetry,
            created_at=None,
        )

    # Acquire a DB session only after LLM inference completes to avoid holding
    # a connection pool slot during long-running external API calls.
    session_gen_fn = request.app.dependency_overrides.get(get_db_session, get_db_session)
    session_gen = session_gen_fn()
    session = await anext(session_gen)
    try:
        repo = ExecutionLogRepository(session)
        saved_record = await repo.create_log(
            profile_name=profile.name,
            input_text=payload.text,
            structured_output=result_dict,
            model_used=telemetry.model_used,
            prompt_tokens=telemetry.prompt_tokens,
            completion_tokens=telemetry.completion_tokens,
            latency_ms=telemetry.latency_ms,
        )
    finally:
        await session_gen.aclose()

    response.status_code = status.HTTP_201_CREATED
    return UniversalAnalyzeResponse(
        id=saved_record.id,
        profile=saved_record.profile_name,
        result=saved_record.structured_output,
        telemetry=telemetry,
        created_at=saved_record.created_at,
    )


@router.get("/stream", summary="Stream real-time LLM token generation via SSE")
async def stream_completion(
    prompt: Annotated[str, Query(min_length=3, max_length=5000, description="Prompt for the LLM")],
    llm: LLMOrchestratorDep,
) -> StreamingResponse:
    async def event_generator():
        async for token in llm.stream_raw_completion(prompt):
            # JSON-encode chunks so newlines inside tokens do not break SSE framing
            yield f"data: {json.dumps({'token': token}, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")
