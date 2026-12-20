import json
from collections.abc import AsyncGenerator

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.v1.analyze import get_llm_orchestrator
from app.api.v1.knowledge import get_embedding_provider
from app.core.config import FieldLimits
from app.core.security import verify_access_and_rate_limit
from app.db.repositories import KnowledgeRepository
from app.db.session import get_db_session
from app.domain.tools import build_default_tool_registry
from app.services.agent_engine import AgentEngine, AgentRunResult
from app.services.llm_provider import LLMOrchestrator
from app.services.rag_engine import HybridRAGEngine

router = APIRouter(
    prefix="/agent",
    tags=["Autonomous Agent"],
    dependencies=[Depends(verify_access_and_rate_limit)],
)


class AgentRunRequest(BaseModel):
    """Input payload for autonomous tool-calling agent execution."""

    goal: str = Field(
        min_length=FieldLimits.ANALYZE_TEXT_MIN_LEN,
        max_length=FieldLimits.ANALYZE_TEXT_MAX_LEN,
        description="User task that may require knowledge retrieval and/or exact arithmetic.",
    )
    max_iterations: int = Field(default=5, ge=1, le=10, description="Maximum reasoning/tool steps.")


def get_agent_engine(
    session: AsyncSession = Depends(get_db_session),
    llm: LLMOrchestrator = Depends(get_llm_orchestrator),
    embedder=Depends(get_embedding_provider),
) -> AgentEngine:
    rag_engine = HybridRAGEngine(
        knowledge_repo=KnowledgeRepository(session),
        embedder=embedder,
        llm_orchestrator=llm,
    )
    registry = build_default_tool_registry(rag_engine=rag_engine)
    return AgentEngine(llm_orchestrator=llm, tool_provider=registry)


@router.post("/run", response_model=AgentRunResult)
async def run_agent(
    payload: AgentRunRequest,
    engine: AgentEngine = Depends(get_agent_engine),
) -> AgentRunResult:
    """Execute the ReAct loop and return the final answer with full step-by-step trace."""
    engine.max_iterations = payload.max_iterations
    return await engine.run(payload.goal)


@router.post("/stream")
async def stream_agent(
    payload: AgentRunRequest,
    engine: AgentEngine = Depends(get_agent_engine),
) -> StreamingResponse:
    """Stream each reasoning/tool event in real time using Server-Sent Events (SSE)."""
    engine.max_iterations = payload.max_iterations

    async def _event_stream() -> AsyncGenerator[str, None]:
        async for event in engine.stream_run(payload.goal):
            yield f"data: {json.dumps(event.model_dump(), ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(_event_stream(), media_type="text/event-stream")
