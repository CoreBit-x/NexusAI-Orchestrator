import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text

from app.api.v1.agent import router as agent_router
from app.api.v1.analyze import router as analyze_router
from app.api.v1.knowledge import router as knowledge_router
from app.api.v1.telemetry import router as telemetry_router
from app.core.config import settings
from app.core.exceptions import NexusBaseError
from app.db import models  # noqa: F401  # Ensure ORM models are registered on Base.metadata
from app.db.session import Base, engine
from app.services.mcp_manager import MCPCatalogManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with engine.begin() as conn:
        if settings.db_backend == "postgresql":
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await conn.run_sync(Base.metadata.create_all)

    mcp_manager = MCPCatalogManager(
        config_path=os.getenv("MCP_SERVERS_CONFIG"),
        disallowed_tools={"delete_file", "execute_shell_command"},
        max_output_chars=8000,
    )
    await mcp_manager.startup()
    app.state.mcp_manager = mcp_manager
    try:
        yield
    finally:
        await mcp_manager.shutdown()
        await engine.dispose()


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Production-Grade AI Orchestration & Hybrid RAG Platform: "
        "universal structured data extraction, hybrid retrieval (Dense + BM25 + RRF), "
        "multilingual prompt guardrails, and FinOps telemetry."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(NexusBaseError)
async def nexus_domain_exception_handler(request: Request, exc: NexusBaseError) -> JSONResponse:
    """Global exception handler converting domain errors into structured JSON HTTP responses."""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error_type": exc.__class__.__name__,
            "detail": exc.message,
            "path": str(request.url.path),
        },
    )


app.include_router(analyze_router, prefix="/api/v1")
app.include_router(knowledge_router, prefix="/api/v1")
app.include_router(telemetry_router, prefix="/api/v1")
app.include_router(agent_router, prefix="/api/v1")


@app.get("/health", tags=["System"], summary="Service healthcheck and active provider status")
async def health_check():
    return {
        "status": "healthy",
        "service": settings.app_name,
        "version": settings.app_version,
        "db_backend": settings.db_backend,
        "embedding_provider": settings.embedding_provider,
    }
