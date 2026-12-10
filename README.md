# NexusAI Orchestrator

[![CI Pipeline](actions/workflows/ci.yml/badge.svg)](actions/workflows/ci.yml)
[![Python 3.12+](https://shields.io)](https://python.org)
[![FastAPI](https://shields.io)](https://tiangolo.com)
[![License: Non-Commercial](https://shields.io)](./LICENSE)

**Production-Grade AI Orchestration & Hybrid RAG Platform** built with asynchronous Python, FastAPI, and SQLAlchemy 2.0.  
Designed for reliable structured data extraction, two-stage hybrid knowledge retrieval, prompt security guardrails, and FinOps token telemetry across local inference engines (`llama.cpp`, `vLLM`, `Ollama`) and cloud OpenAI-compatible APIs.

---

## Key Engineering Highlights

* **Guaranteed Structured Outputs + Self-Correction Loop:** Extracts strict Pydantic v2 models (`finance`, `legal`, `support`, `universal`) or dynamic on-the-fly `custom_json_schema`. Automatically strips reasoning blocks (`<think>...</think>`) and retries malformed JSON with validation error feedback.
* **Hybrid RAG Engine (`Dense + BM25 + Weighted RRF`):** Combines semantic vector search (Cosine Similarity over normalized embeddings) with sparse lexical matching (Okapi BM25) aggregated via Weighted Reciprocal Rank Fusion (`k = 60.0`) and inline `[Source N]` citations.
* **Multi-Layered Security Guardrails:**
  * Precompiled multilingual heuristic filters blocking direct prompt injections / jailbreaks (EN, RU, ZH, ES, DE, FR).
  * XML context isolation (`<context_data>`) protecting RAG synthesis from indirect prompt injections inside uploaded documents.
  * Filename sanitization against path traversal and sliding-window per-IP rate limiting + constant-time `X-API-Key` verification.
* **Observability & FinOps Telemetry:** Tracks per-request prompt/completion tokens (including self-correction retries) and end-to-end latency (`latency_ms`) with SQL-level aggregation endpoints.
* **Real-Time SSE Streaming:** Asynchronous Server-Sent Events (`/api/v1/analyze/stream`) with JSON-framed token chunks to preserve low Time-To-First-Token (TTFT).
* **Swappable Infrastructure Adapters:** Switch seamlessly between local HuggingFace embeddings (`sentence-transformers` via `asyncio.to_thread`) and remote `/v1/embeddings`, as well as SQLite (local dev) and PostgreSQL 16 (Docker/Prod) via environment variables.

---

## System Architecture

```mermaid
flowchart TD
    Client([HTTP Client / Swagger UI]) --> Security[Security & Sliding-Window Rate Limiter]
    Security --> Router{FastAPI v1 Routers}

    Router -->|POST /analyze| Guard[Multilingual Prompt Guardrails]
    Guard --> Orchestrator[LLM Orchestrator]
    Orchestrator <-->|Self-Correction Loop| LLM[(LLM Inference Server\nllama.cpp / vLLM / OpenAI)]
    Orchestrator --> LogRepo[(PostgreSQL / SQLite\ntask_execution_logs)]

    Router -->|GET /analyze/stream| Stream[SSE Token Generator]
    Stream <--> LLM

    Router -->|POST /knowledge/upload| Chunker[Recursive Text Chunker]
    Chunker --> Embedder[Embedding Provider\nLocal E5 / Remote API]
    Embedder --> ChunkRepo[(PostgreSQL / SQLite\ndocument_chunks)]

    Router -->|POST /knowledge/query| HybridRAG[Hybrid RAG Engine]
    HybridRAG -->|Dense Cosine| ChunkRepo
    HybridRAG -->|Sparse Okapi BM25| ChunkRepo
    HybridRAG -->|Weighted RRF| GroundedLLM[Grounded Synthesis\n&lt;context_data&gt; Isolation]
    GroundedLLM <--> LLM

    Router -->|GET /telemetry/*| LogRepo
```

---

## Project Structure

```text
NexusAI-Orchestrator/
├── app/
│   ├── api/v1/              # Versioned REST endpoints (analyze, knowledge, telemetry)
│   ├── core/                # Pydantic settings, domain exceptions, guardrails, rate limiter
│   ├── db/                  # Async SQLAlchemy 2.0 engine, ORM models, Repository pattern
│   ├── domain/              # Strategy + Registry task profiles & Pydantic v2 contracts
│   ├── services/            # LLM orchestrator, embedding adapters, Hybrid RAG engine
│   └── main.py              # FastAPI app assembly, lifespan hooks, global error handler
├── tests/                   # Isolated in-memory SQLite integration & unit test suite
├── .github/workflows/       # GitHub Actions CI (Ruff linter + Pytest)
├── Dockerfile               # Multi-layer Python 3.12 container image
├── docker-compose.yml       # FastAPI + PostgreSQL 16 orchestration
├── .env.example             # Environment configuration template
└── requirements.txt         # Pinned production dependencies
```

---

## Quick Start

### Option 1: Run with Docker Compose (FastAPI + PostgreSQL 16)

1. Clone the repository:
   ```bash
   git clone https://github.com/CoreBit-x/NexusAI-Orchestrator
   cd NexusAI-Orchestrator
   ```

2. Configure environment variables (optional — sensible defaults are preconfigured):
   ```bash
   cp .env.example .env
   ```

3. Start the stack:
   ```bash
   docker compose up --build
   ```
   Open interactive Swagger UI at **`http://127.0.0`**.

---

### Option 2: Local Development (SQLite + Local Virtual Environment)

1. Create and activate a virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. Start your OpenAI-compatible LLM server (e.g., `llama.cpp`, `vLLM`, or `Ollama`) and point `LLM_BASE_URL` in `.env` to its `/v1` endpoint.

3. Launch the API server:
   ```bash
   uvicorn app.main:app --reload --port 8000
   ```

---

## API Usage Examples

### Structured Financial Extraction (`GET /api/v1/analyze/profiles`)
```bash
curl -X 'GET' \
  'http://127.0.0.1:8000/api/v1/analyze/profiles' \
  -H 'accept: */*'
```

### Structured Financial Extraction (`POST /api/v1/analyze`)
```bash
curl -X 'POST' \
  'http://127.0.0.1:8000/api/v1/analyze' \
  -H 'accept: */*' \
  -H 'Content-Type: application/json' \
  -d '{
  "text": "Sberbank board of directors recommended record annual dividend payouts following a 12% net profit increase.",
    "profile": "finance",
    "save_to_db": true
}'
```


### Upload Documents to Hybrid RAG (`POST /api/v1/knowledge/upload`)
```bash
curl -X 'POST' \
  'http://127.0.0.1:8000/api/v1/knowledge/upload?run_in_background=true' \
  -H 'accept: */*' \
  -H 'Content-Type: multipart/form-data' \
  -F 'files=@nexus_handbook.md;type=text/markdown'
```

### Query Knowledge Base with Citations (`POST /api/v1/knowledge/query`)
```bash
curl -X 'POST' \
  'http://127.0.0.1:8000/api/v1/knowledge/query' \
  -H 'accept: */*' \
  -H 'Content-Type: application/json' \
  -d '{
  "question": "What is the resolution SLA for P1 critical incidents?",
  "top_k": 4
}'
```

### Real-Time SSE Token Streaming (`GET /api/v1/analyze/stream`)
```bash
curl -X 'GET' \
  'http://127.0.0.1:8000/api/v1/analyze/stream?prompt=Explain%20Hybrid%20RAG%20in%20one%20sentence' \
  -H 'accept: */*'
```

---

## Running Tests

The test suite uses an isolated in-memory SQLite database (`aiosqlite`), `ASGITransport`, and deterministic mock providers so all unit and integration tests run in under a second without external GPU or network dependencies:

```bash
pytest -v
```

---

## License & Attribution

Copyright (c) 2026 **CoreBit-x**.  
This project is distributed under the [Proprietary Non-Commercial License with Attribution](./LICENSE):

* **Free for personal, educational, and non-commercial research use**, provided you retain the copyright notice and include a visible link to the original repository: `https://github.com/CoreBit-x/NexusAI-Orchestrator`.
* **Commercial use is strictly prohibited** without prior written consent and a separate commercial agreement from the author.
