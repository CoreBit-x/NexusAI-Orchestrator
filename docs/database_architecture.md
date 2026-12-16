# Database Architecture & Hybrid Search Optimization

## Overview
NexusAI Orchestrator uses a **Dialect-Aware Repository Pattern** (`KnowledgeRepository.is_postgres` & `ExecutionLogRepository`) to maintain zero-dependency fast unit tests on in-memory SQLite while leveraging native PostgreSQL 16+ capabilities (`pgvector`, `tsvector`, `PERCENTILE_CONT`) in production.

## Entity-Relationship Diagram

```mermaid
erDiagram
    TASK_EXECUTION_LOGS {
        serial id PK
        varchar(64) profile_name
        text input_text
        json structured_output
        varchar(500) model_used
        int prompt_tokens
        int completion_tokens
        float latency_ms
        timestamptz created_at
    }

    DOCUMENT_CHUNKS {
        serial id PK
        varchar(255) source_filename
        int chunk_index
        text content
        tsvector search_vector "GENERATED STORED (EN+RU)"
        halfvec(384) embedding "384-dim float16"
        timestamptz created_at
    }
```

## Key Engineering Decisions

### 1. Native Single-Pass Hybrid RAG (pgvector + FTS + RRF)
Instead of loading thousands of embeddings into Python memory, hybrid retrieval executes inside a single PostgreSQL CTE pipeline (`KnowledgeRepository.hybrid_search_postgres`):
* **Dense Retrieval (`halfvec` + HNSW):** Uses 16-bit half-precision vectors (`halfvec(384)`) with Cosine Distance (`<=>`), reducing HNSW index RAM footprint by **50%** with negligible recall loss.
* **Sparse Lexical Search (`tsvector` + GIN):** Combines `english` and `russian` morphological stemmers via a `GENERATED ALWAYS AS ... STORED` column (`search_vector`) and normalizes document length bias via `ts_rank_cd(..., 32)`.
* **Weighted Reciprocal Rank Fusion:** Merges both candidate sets via `FULL OUTER JOIN` and computes weighted RRF scores directly in SQL.

### 2. Indexing Strategy
* **`ix_document_chunks_search_vector` (`GIN (search_vector)`):** Accelerates bilingual (`english` + `russian`) full-text search across chunk contents.
* **`ix_document_chunks_embedding_hnsw` (`HNSW (embedding halfvec_cosine_ops)`):** Configured with `m = 16, ef_construction = 64` and runtime `SET LOCAL hnsw.ef_search = 100`.
* **`ix_document_chunks_source_chunk_idx` (`B-Tree (source_filename, chunk_index)`):** Optimizes document-scoped filtering and ordered chunk retrieval.
* **`ix_task_logs_profile_created` (`B-Tree (profile_name, created_at)`):** Follows the *Equality -> Range/Sort* rule for fast per-profile SLA dashboards.

### 3. Connection Pool Protection & FinOps Telemetry
* Search queries apply transaction-scoped `SET LOCAL statement_timeout = '2000ms'` to prevent slow queries from exhausting the FastAPI async connection pool.
* `GET /api/v1/telemetry/sla-analytics` computes exact `p50` and `p95` latencies via `PERCENTILE_CONT` alongside per-profile token usage and estimated USD spend.

## Verifying Query Plans (`EXPLAIN (ANALYZE, BUFFERS)`)

To inspect the PostgreSQL query planner and verify `Index Scan` usage on HNSW and GIN indexes in a live Docker environment:

```sql
EXPLAIN (ANALYZE, BUFFERS)
SELECT id, source_filename, chunk_index
FROM document_chunks
ORDER BY embedding <=> array_fill(0.05, ARRAY[384])::vector::halfvec ASC
LIMIT 10;
```

Expected planner behavior on indexed datasets:
* **`ix_document_chunks_embedding_hnsw`** handles approximate nearest-neighbor sorting via `Index Scan` in sub-millisecond time without sequential table scans.
* **`ix_document_chunks_search_vector`** accelerates bilingual (`english` + `russian`) `@@` full-text filtering via `Bitmap Index Scan`.
