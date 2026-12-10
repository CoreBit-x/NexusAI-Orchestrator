import hashlib
import math
from typing import Any

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.api.v1.analyze import get_llm_orchestrator
from app.api.v1.knowledge import get_embedding_provider
from app.core.security import PromptGuardrails, rate_limiter
from app.db.session import Base, get_db_session
from app.domain.profiles import TaskProfile
from app.domain.schemas import ExecutionTelemetryMeta
from app.main import app


class FakeEmbeddingProvider:
    """Deterministic embedding generator for fast unit/integration tests without PyTorch overhead."""

    @staticmethod
    def _text_to_vec(text: str, dims: int = 16) -> list[float]:
        digest = hashlib.sha256(text.lower().encode("utf-8")).digest()
        raw = [float(digest[i]) / 255.0 for i in range(dims)]
        norm = math.sqrt(sum(x * x for x in raw)) or 1.0
        return [x / norm for x in raw]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._text_to_vec(t) for t in texts]

    async def embed_query(self, query: str) -> list[float]:
        return self._text_to_vec(query)


class FakeLLMOrchestrator:
    """Mock LLM orchestrator simulating structured outputs while enforcing real input guardrails."""

    async def execute_structured_task(
        self,
        raw_text: str,
        profile: TaskProfile,
        custom_json_schema: dict[str, Any] | None = None,
        max_retries: int = 3,
    ) -> tuple[dict[str, Any], ExecutionTelemetryMeta]:
        # Run actual guardrail validation so security checks are tested end-to-end
        PromptGuardrails.validate_user_input(raw_text)

        telemetry = ExecutionTelemetryMeta(
            model_used="mock-qwen-2.5",
            prompt_tokens=120,
            completion_tokens=45,
            latency_ms=15.5,
        )

        if custom_json_schema is not None:
            return {"custom_ok": True, "extracted_length": len(raw_text)}, telemetry

        if profile.name == "finance":
            return {
                "ticker": "SBER",
                "sentiment": "positive",
                "confidence": 0.96,
                "key_drivers": ["Record dividend payout"],
                "summary": "Positive financial news regarding Sberbank.",
            }, telemetry

        if profile.name == "legal":
            return {
                "document_type": "Supply Agreement",
                "risk_level": "high",
                "detected_risks": ["Unilateral 50% penalty clause"],
                "recommendations": "Reduce penalty rate to 0.1% per day.",
            }, telemetry

        if profile.name == "support":
            return {
                "category": "bug",
                "urgency": "blocker",
                "user_emotion": "angry",
                "action_plan": "Inspect authentication service error logs.",
            }, telemetry

        return {
            "topic": "Test Topic",
            "entities": ["NexusAI"],
            "key_facts": ["System operates as expected"],
            "summary": "Universal text summary.",
        }, telemetry

    async def generate_grounded_answer(
        self,
        question: str,
        context_blocks: list[str],
    ) -> tuple[str, ExecutionTelemetryMeta]:
        PromptGuardrails.validate_user_input(question)
        telemetry = ExecutionTelemetryMeta(
            model_used="mock-qwen-2.5",
            prompt_tokens=200,
            completion_tokens=60,
            latency_ms=22.0,
        )
        return f"Grounded answer based on retrieved context ({len(context_blocks)} chunks) [Source 1].", telemetry

    async def stream_raw_completion(self, prompt: str):
        PromptGuardrails.validate_user_input(prompt)
        for chunk in ["Hello", ", ", "NexusAI", "!"]:
            yield chunk


@pytest.fixture(autouse=True)
def reset_rate_limiter():
    """Reset in-memory sliding-window rate limiter state before each test."""
    rate_limiter._requests.clear()


@pytest_asyncio.fixture
async def client():
    """Provide an async HTTP test client backed by an isolated in-memory SQLite DB and mocked AI providers."""
    test_engine = create_async_engine("sqlite+aiosqlite:///:memory:", echo=False)
    test_session_factory = async_sessionmaker(bind=test_engine, class_=AsyncSession, expire_on_commit=False)

    async with test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async def override_get_db():
        async with test_session_factory() as session:
            yield session

    app.dependency_overrides[get_db_session] = override_get_db
    app.dependency_overrides[get_llm_orchestrator] = lambda: FakeLLMOrchestrator()
    app.dependency_overrides[get_embedding_provider] = lambda: FakeEmbeddingProvider()

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        yield ac

    app.dependency_overrides.clear()
    await test_engine.dispose()
