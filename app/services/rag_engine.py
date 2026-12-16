import math
import re
from collections import Counter

from app.core.config import settings
from app.db.models import DocumentChunk
from app.db.repositories import KnowledgeRepository
from app.domain.schemas import ExecutionTelemetryMeta, RAGQueryResponse, RAGSourceCitation
from app.services.embedding_provider import BaseEmbeddingProvider
from app.services.llm_provider import LLMOrchestrator

_TOKEN_RE = re.compile(r"[a-zа-яё0-9]+")


class RecursiveTextChunker:
    """Structure-aware text splitter preserving paragraph/sentence boundaries and chunk overlap."""

    SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ", "")

    def __init__(
        self,
        chunk_size: int = settings.rag_chunk_size,
        chunk_overlap: int = settings.rag_chunk_overlap,
    ):
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be strictly less than chunk_size.")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split_text(self, text: str) -> list[str]:
        cleaned = text.strip()
        if not cleaned:
            return []
        if len(cleaned) <= self.chunk_size:
            return [cleaned]

        chunks: list[str] = []
        start = 0
        text_len = len(cleaned)

        while start < text_len:
            end = min(start + self.chunk_size, text_len)
            if end < text_len:
                # Search for the nearest natural boundary in the second half of the window
                best_split = -1
                for sep in self.SEPARATORS[:-1]:
                    pos = cleaned.rfind(sep, start + self.chunk_size // 2, end)
                    if pos != -1:
                        best_split = pos + len(sep)
                        break
                if best_split != -1:
                    end = best_split

            chunk = cleaned[start:end].strip()
            if chunk:
                chunks.append(chunk)

            if end >= text_len:
                break

            start = max(end - self.chunk_overlap, start + 1)

        return chunks


class HybridRAGEngine:
    """
    Hybrid Retrieval-Augmented Generation engine combining:
    - Dense semantic vector search (Cosine Similarity);
    - Sparse lexical search (Okapi BM25);
    - Weighted Reciprocal Rank Fusion (RRF) for rank aggregation;
    - Fact-grounded LLM synthesis with inline source citations.
    """

    def __init__(
        self,
        knowledge_repo: KnowledgeRepository,
        embedder: BaseEmbeddingProvider,
        llm_orchestrator: LLMOrchestrator,
    ):
        self.knowledge_repo = knowledge_repo
        self.embedder = embedder
        self.llm_orchestrator = llm_orchestrator
        self.chunker = RecursiveTextChunker()

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Lowercase and extract alphanumeric tokens for BM25 lexical matching."""
        return _TOKEN_RE.findall(text.lower())

    @staticmethod
    def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
        """Compute cosine similarity between two dense embedding vectors."""
        if not vec_a or not vec_b or len(vec_a) != len(vec_b):
            return 0.0

        dot_product = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
        norm_a = math.sqrt(sum(a * a for a in vec_a))
        norm_b = math.sqrt(sum(b * b for b in vec_b))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0

        return dot_product / (norm_a * norm_b)

    @classmethod
    def compute_bm25_scores(
        cls,
        query: str,
        corpus_texts: list[str],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> list[float]:
        """Compute Okapi BM25 lexical relevance scores across all document chunks."""
        query_tokens = cls._tokenize(query)
        if not query_tokens or not corpus_texts:
            return [0.0] * len(corpus_texts)

        tokenized_docs = [cls._tokenize(doc) for doc in corpus_texts]
        num_docs = len(tokenized_docs)
        avg_doc_len = sum(len(d) for d in tokenized_docs) / max(num_docs, 1)

        # Document frequency (DF): number of documents containing each unique token
        df: Counter[str] = Counter()
        for doc_tokens in tokenized_docs:
            for token in set(doc_tokens):
                df[token] += 1

        scores: list[float] = []
        for doc_tokens in tokenized_docs:
            doc_len = len(doc_tokens)
            term_freqs = Counter(doc_tokens)
            score = 0.0

            for q_token in query_tokens:
                if q_token not in term_freqs:
                    continue
                freq = term_freqs[q_token]
                doc_freq = df[q_token]
                idf = math.log((num_docs - doc_freq + 0.5) / (doc_freq + 0.5) + 1.0)
                numerator = freq * (k1 + 1.0)
                denominator = freq + k1 * (1.0 - b + b * (doc_len / max(avg_doc_len, 1e-6)))
                score += idf * (numerator / denominator)

            scores.append(score)

        return scores

    async def index_document(self, filename: str, content: str) -> int:
        """Split a document into chunks, compute dense embeddings, and persist them idempotently."""
        await self.knowledge_repo.delete_by_filename(filename)

        text_chunks = self.chunker.split_text(content)
        if not text_chunks:
            return 0

        embeddings = await self.embedder.embed_documents(text_chunks)
        db_chunks = [
            DocumentChunk(
                source_filename=filename,
                chunk_index=idx,
                content=chunk_text,
                embedding=vector,
            )
            for idx, (chunk_text, vector) in enumerate(zip(text_chunks, embeddings, strict=True))
        ]
        return await self.knowledge_repo.add_chunks_bulk(db_chunks)

    async def query_knowledge_base(
        self,
        question: str,
        top_k: int = settings.rag_top_k,
        source_filename: str | None = None,
    ) -> RAGQueryResponse:
        """Execute hybrid retrieval (Dense + BM25 + Weighted RRF) and synthesize a grounded LLM answer."""
        query_vector = await self.embedder.embed_query(question)
        w_vec = settings.rag_vector_weight
        w_bm25 = 1.0 - w_vec

        # =================================================================
        # FAST PATH (PostgreSQL): Single-pass pgvector (halfvec) + FTS + RRF
        # =================================================================
        if self.knowledge_repo.is_postgres:
            pg_results = await self.knowledge_repo.hybrid_search_postgres(
                query_text=question,
                query_embedding=query_vector,
                top_k=top_k,
                source_filename=source_filename,
                dense_weight=w_vec,
                lexical_weight=w_bm25,
            )
            if not pg_results:
                return RAGQueryResponse(
                    answer="No relevant information was found in the uploaded documents to answer this question.",
                    citations=[],
                    telemetry=ExecutionTelemetryMeta(
                        model_used="none",
                        prompt_tokens=0,
                        completion_tokens=0,
                        latency_ms=0.0,
                    ),
                )

            context_blocks: list[str] = []
            citations: list[RAGSourceCitation] = []
            for rank_num, item in enumerate(pg_results, start=1):
                context_blocks.append(
                    f"<context_data>\n[Source {rank_num}] (file: {item.source_filename}, chunk #{item.chunk_index}):\n"
                    f"{item.content}\n</context_data>"
                )
                citations.append(
                    RAGSourceCitation(
                        chunk_id=item.id,
                        source_filename=item.source_filename,
                        chunk_index=item.chunk_index,
                        hybrid_score=item.hybrid_score,
                        excerpt=item.content[:220],
                    )
                )

            answer, telemetry = await self.llm_orchestrator.generate_grounded_answer(
                question=question,
                context_blocks=context_blocks,
            )
            return RAGQueryResponse(answer=answer, citations=citations, telemetry=telemetry)

        # =================================================================
        # FALLBACK PATH (SQLite / In-Memory Tests): Python Cosine + BM25 + RRF
        # =================================================================
        chunks = await self.knowledge_repo.get_all_chunks(source_filename=source_filename)
        if not chunks:
            return RAGQueryResponse(
                answer="No relevant information was found in the uploaded documents to answer this question.",
                citations=[],
                telemetry=ExecutionTelemetryMeta(
                    model_used="none",
                    prompt_tokens=0,
                    completion_tokens=0,
                    latency_ms=0.0,
                ),
            )

        # 1. Dense semantic vector retrieval
        vector_scores = [self.cosine_similarity(query_vector, ch.embedding) for ch in chunks]

        # 2. Sparse lexical retrieval (Okapi BM25)
        corpus_texts = [ch.content for ch in chunks]
        bm25_scores = self.compute_bm25_scores(question, corpus_texts)

        # 3. Weighted Reciprocal Rank Fusion (RRF)
        vec_ranks = {
            idx: rank
            for rank, (idx, _) in enumerate(sorted(enumerate(vector_scores), key=lambda x: x[1], reverse=True), start=1)
        }
        bm25_ranks = {
            idx: rank
            for rank, (idx, _) in enumerate(sorted(enumerate(bm25_scores), key=lambda x: x[1], reverse=True), start=1)
        }

        rrf_k = 60.0
        scored_indices: list[tuple[int, float]] = []
        for idx in range(len(chunks)):
            rrf_score = w_vec * (1.0 / (rrf_k + vec_ranks[idx])) + w_bm25 * (1.0 / (rrf_k + bm25_ranks[idx]))
            scored_indices.append((idx, rrf_score))

        scored_indices.sort(key=lambda x: x[1], reverse=True)
        top_results = scored_indices[:top_k]

        # 4. Assemble cited context blocks for the LLM and structured citations for the client
        context_blocks = []
        citations = []

        for rank_num, (idx, hybrid_score) in enumerate(top_results, start=1):
            ch = chunks[idx]
            context_blocks.append(
                f"<context_data>\n[Source {rank_num}] (file: {ch.source_filename}, chunk #{ch.chunk_index}):\n"
                f"{ch.content}\n</context_data>"
            )
            citations.append(
                RAGSourceCitation(
                    chunk_id=ch.id,
                    source_filename=ch.source_filename,
                    chunk_index=ch.chunk_index,
                    hybrid_score=round(hybrid_score, 6),
                    excerpt=ch.content[:220],
                )
            )

        answer, telemetry = await self.llm_orchestrator.generate_grounded_answer(
            question=question,
            context_blocks=context_blocks,
        )
        return RAGQueryResponse(answer=answer, citations=citations, telemetry=telemetry)

