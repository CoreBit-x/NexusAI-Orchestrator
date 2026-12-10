import asyncio
import logging
import threading
from typing import Protocol

from openai import AsyncOpenAI

from app.core.config import settings

logger = logging.getLogger(__name__)


class BaseEmbeddingProvider(Protocol):
    """Unified structural interface for any embedding provider."""

    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    async def embed_query(self, query: str) -> list[float]: ...


class LocalHuggingFaceEmbedder:
    """Local sentence-transformers embedding provider with thread-safe lazy model loading."""

    def __init__(self, model_name: str = settings.local_embedding_model):
        self.model_name = model_name
        self._model = None
        self._load_lock = threading.Lock()

    def _get_model(self):
        if self._model is None:
            with self._load_lock:
                if self._model is None:
                    # Lazy import avoids loading heavy PyTorch dependencies on module import
                    from sentence_transformers import SentenceTransformer

                    logger.info("Loading local embedding model: %s", self.model_name)
                    self._model = SentenceTransformer(self.model_name)
        return self._model

    def _encode_sync(self, texts: list[str]) -> list[list[float]]:
        model = self._get_model()
        # normalize_embeddings=True produces unit vectors so cosine similarity equals dot product
        vectors = model.encode(texts, normalize_embeddings=True)
        return [vec.tolist() for vec in vectors]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        # Asymmetric prefixes ("passage: " / "query: ") are required by E5 embedding models
        prefixed = [f"passage: {t}" for t in texts]
        return await asyncio.to_thread(self._encode_sync, prefixed)

    async def embed_query(self, query: str) -> list[float]:
        prefixed = [f"query: {query}"]
        vectors = await asyncio.to_thread(self._encode_sync, prefixed)
        return vectors[0]


class OpenAIAPIEmbedder:
    """Remote embedding provider using an OpenAI-compatible /v1/embeddings endpoint."""

    def __init__(
        self,
        base_url: str = settings.api_embedding_base_url,
        api_key: str = settings.api_embedding_api_key,
        model_name: str = settings.api_embedding_model,
    ):
        self.client = AsyncOpenAI(base_url=base_url, api_key=api_key)
        self.model_name = model_name

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        response = await self.client.embeddings.create(model=self.model_name, input=texts)
        return [item.embedding for item in response.data]

    async def embed_query(self, query: str) -> list[float]:
        vectors = await self.embed_documents([query])
        return vectors[0]


def create_embedding_provider() -> BaseEmbeddingProvider:
    """Factory selecting the configured embedding provider from application settings."""
    if settings.embedding_provider == "api":
        logger.info("Initialized remote API embedding provider (/v1/embeddings).")
        return OpenAIAPIEmbedder()
    logger.info("Initialized local HuggingFace embedding provider (sentence-transformers).")
    return LocalHuggingFaceEmbedder()
