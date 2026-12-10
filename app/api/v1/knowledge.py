import logging
import os
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, UploadFile, status

from app.api.v1.analyze import LLMOrchestratorDep
from app.core.security import verify_access_and_rate_limit
from app.db.repositories import KnowledgeRepository
from app.db.session import SessionDep, async_session_factory
from app.domain.schemas import RAGQueryRequest, RAGQueryResponse
from app.services.embedding_provider import BaseEmbeddingProvider, create_embedding_provider
from app.services.llm_provider import LLMOrchestrator
from app.services.rag_engine import HybridRAGEngine

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/knowledge",
    tags=["Hybrid RAG Knowledge Base"],
    dependencies=[Depends(verify_access_and_rate_limit)],
)

_embedder_instance: BaseEmbeddingProvider | None = None


def get_embedding_provider() -> BaseEmbeddingProvider:
    """Lazy singleton for the embedding provider (avoids heavy model loading on import)."""
    global _embedder_instance
    if _embedder_instance is None:
        _embedder_instance = create_embedding_provider()
    return _embedder_instance


EmbedderDep = Annotated[BaseEmbeddingProvider, Depends(get_embedding_provider)]


def get_rag_engine(
    session: SessionDep,
    embedder: EmbedderDep,
    llm: LLMOrchestratorDep,
) -> HybridRAGEngine:
    """Dependency factory assembling the HybridRAGEngine per request."""
    return HybridRAGEngine(
        knowledge_repo=KnowledgeRepository(session),
        embedder=embedder,
        llm_orchestrator=llm,
    )


RAGDep = Annotated[HybridRAGEngine, Depends(get_rag_engine)]


def _sanitize_filename(raw_filename: str | None) -> str:
    """Strip directory components and reject path traversal attempts."""
    if not raw_filename:
        return ""

    # Normalize backslashes so Windows-style paths are stripped on POSIX systems as well.
    normalized_path = raw_filename.replace("\\", "/")
    clean_name = os.path.basename(normalized_path).strip()

    if not clean_name or clean_name in {".", ".."} or "/" in clean_name or "\\" in clean_name:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid filename: '{raw_filename}'.",
        )
    return clean_name


async def _background_index_documents(
    docs: list[tuple[str, str]],
    embedder: BaseEmbeddingProvider,
    llm: LLMOrchestrator,
) -> None:
    """Index documents in the background using an isolated database session."""
    # Open a dedicated session because the request-scoped session closes once the response is sent.
    async with async_session_factory() as bg_session:
        repo = KnowledgeRepository(bg_session)
        rag = HybridRAGEngine(knowledge_repo=repo, embedder=embedder, llm_orchestrator=llm)
        for filename, text in docs:
            try:
                chunks_count = await rag.index_document(filename=filename, content=text)
                logger.info("Background indexing completed: '%s' (%d chunks)", filename, chunks_count)
            except Exception:
                logger.exception("Background indexing failed for '%s'", filename)


@router.post(
    "/upload",
    status_code=status.HTTP_201_CREATED,
    summary="Upload documents (.txt/.md) to the RAG knowledge base",
)
async def upload_documents(
    background_tasks: BackgroundTasks,
    rag: RAGDep,
    embedder: EmbedderDep,
    llm: LLMOrchestratorDep,
    files: Annotated[
        list[UploadFile],
        File(
            description="Select one or more text files (.txt, .md)",
            json_schema_extra={"items": {"type": "string", "format": "binary"}},
        ),
    ],
    run_in_background: bool = False,
):
    valid_docs: list[tuple[str, str]] = []
    skipped: list[str] = []

    for f in files:
        if not f.filename:
            skipped.append("unknown (missing filename)")
            continue

        safe_name = _sanitize_filename(f.filename)
        if not safe_name.lower().endswith((".txt", ".md")):
            skipped.append(f"{safe_name} (unsupported extension)")
            continue

        raw = await f.read()
        text = raw.decode("utf-8", errors="ignore").strip()
        if len(text) >= 10:
            valid_docs.append((safe_name, text))
        else:
            skipped.append(f"{safe_name} (too short: < 10 chars)")

    if not valid_docs:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No valid .txt or .md files provided (minimum 10 characters required).",
        )

    if run_in_background:
        background_tasks.add_task(_background_index_documents, valid_docs, embedder, llm)
        return {
            "status": "queued",
            "files_queued": [name for name, _ in valid_docs],
            "skipped": skipped,
        }

    indexed_summary: dict[str, int] = {}
    for filename, text in valid_docs:
        chunks_count = await rag.index_document(filename=filename, content=text)
        indexed_summary[filename] = chunks_count

    return {
        "status": "indexed",
        "indexed_chunks_per_file": indexed_summary,
        "skipped": skipped,
    }


@router.post(
    "/query",
    response_model=RAGQueryResponse,
    status_code=status.HTTP_200_OK,
    summary="Query the knowledge base using Hybrid RAG (Vector + BM25 + RRF)",
)
async def query_knowledge_base(
    payload: RAGQueryRequest,
    rag: RAGDep,
) -> RAGQueryResponse:
    return await rag.query_knowledge_base(
        question=payload.question,
        top_k=payload.top_k,
        source_filename=payload.source_filename,
    )


@router.get("/sources", summary="List all indexed documents in the knowledge base")
async def list_indexed_sources(session: SessionDep):
    repo = KnowledgeRepository(session)
    return await repo.list_sources()


@router.delete(
    "/sources/{filename}",
    status_code=status.HTTP_200_OK,
    summary="Delete a document and its chunks from the knowledge base",
)
async def delete_document(
    filename: str,
    session: SessionDep,
):
    safe_name = _sanitize_filename(filename)
    repo = KnowledgeRepository(session)
    deleted_count = await repo.delete_by_filename(safe_name)
    if deleted_count == 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{safe_name}' not found in the knowledge base.",
        )
    return {
        "status": "deleted",
        "filename": safe_name,
        "deleted_chunks": deleted_count,
    }
