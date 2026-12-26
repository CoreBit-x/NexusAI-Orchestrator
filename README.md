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
* **Dual-Engine Hybrid RAG (`Dense + BM25 + Weighted RRF`):** Supports zero-dependency in-memory search (SQLite) for fast CI tests and single-pass native PostgreSQL execution (`pgvector` `halfvec` HNSW index + bilingual EN/RU `tsvector` GIN full-text search + SQL Weighted RRF, `k = 60.0`) with inline `[Source N]` citations. See [Database Architecture & Benchmarks](./docs/database_architecture.md).
* **Multi-Layered Security Guardrails:**
  * Precompiled multilingual heuristic filters blocking direct prompt injections / jailbreaks (EN, RU, ZH, ES, DE, FR).
  * XML context isolation (`<context_data>`) protecting RAG synthesis from indirect prompt injections inside uploaded documents.
  * Filename sanitization against path traversal and sliding-window per-IP rate limiting + constant-time `X-API-Key` verification.
* **Observability & FinOps Telemetry:** Tracks per-request prompt/completion tokens (including self-correction retries) and end-to-end latency (`latency_ms`) with SQL-level aggregation and `p50`/`p95` SLA percentile analytics (`GET /api/v1/telemetry/sla-analytics`).
* **Real-Time SSE Streaming:** Asynchronous Server-Sent Events (`/api/v1/analyze/stream`) with JSON-framed token chunks to preserve low Time-To-First-Token (TTFT).
* **Swappable Infrastructure Adapters:** Switch seamlessly between local HuggingFace embeddings (`sentence-transformers` via `asyncio.to_thread`) and remote `/v1/embeddings`, as well as SQLite (local dev) and PostgreSQL 16 + `pgvector` (Docker/Prod) via environment variables.
* **Tool-Calling Agent Loop (`AgentEngine` + `BaseToolProvider`):** Shares one `AsyncGenerator` across REST (`/api/v1/agent/run`) and SSE (`/api/v1/agent/stream`) with AST math (`safe_eval_math`), Hybrid RAG lookup, and SHA-256 duplicate guards. See [Agent Architecture](./docs/agent_architecture.md).
* **Deferred MCP Tool Catalog (`MCPCatalogManager` + `DeferredMCPToolProvider`):** Connects external Streamable HTTP MCP servers configured in `mcp_servers.json` during FastAPI lifespan startup with per-server fault isolation, environment-variable secret expansion (`${CONTEXT7_API_KEY}`), per-server `allowed_tools` allow-lists, and two-step lazy discovery (`discover_tools` / `call_mcp_tool`) to keep the LLM context window compact. See [MCP, OpenSpec & ECC Architecture](./docs/mcp_and_openspec_architecture.md).
* **Spec-Driven Workflows & ECC Instruction Loader (`OpenSpec` + `ECCInstructionLoader`):** Registers path-traversal-guarded specification readers (`openspec_list_changes`, `openspec_read_change`) alongside a cached, character-budgeted skill loader (`ECCInstructionLoader` with YAML frontmatter stripping) for structured agent engineering.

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
    Embedder --> ChunkRepo[(PostgreSQL + pgvector / SQLite\ndocument_chunks)]

    Router -->|POST /knowledge/query| HybridRAG[Hybrid RAG Engine]
    HybridRAG -->|Dense HNSW / Cosine| ChunkRepo
    HybridRAG -->|Sparse GIN / Okapi BM25| ChunkRepo
    HybridRAG -->|Weighted RRF| GroundedLLM[Grounded Synthesis\n&lt;context_data&gt; Isolation]
    GroundedLLM <--> LLM

    Router -->|GET /telemetry/*| LogRepo

    Router -->|POST /agent/run or /stream| Agent[AgentEngine ReAct Loop]
    Agent <--> Composite[CompositeToolProvider]
    Composite <--> LocalTools[LocalToolRegistry\nAST Math, Hybrid RAG & OpenSpec]
    Composite <--> DeferredMCP[DeferredMCPToolProvider\ndiscover_tools & call_mcp_tool]
    DeferredMCP <--> MCP[(External MCP Servers\nmcp_servers.json)]
    Agent <--> LLM

```

---

## Project Structure

```text
NexusAI-Orchestrator/
├── app/
│   ├── api/v1/              # Versioned REST/SSE endpoints (analyze, knowledge, telemetry, agent)
│   ├── core/                # Pydantic settings, domain exceptions, guardrails, rate limiter
│   ├── db/                  # Async SQLAlchemy 2.0 engine, ORM models, Repository pattern
│   ├── domain/              # Profiles, schemas, tools, Deferred MCP catalog & ECC skill loader
│   ├── services/            # LLM, embeddings, Hybrid RAG, AgentEngine & MCPCatalogManager
│   └── main.py              # FastAPI app assembly, lifespan hooks, global error handler
├── docs/
│   ├── agent_architecture.md            # ReAct tool-calling flow, AST math sandbox & loop guards
│   ├── database_architecture.md         # ER-diagram, HNSW/GIN indexing strategy & EXPLAIN ANALYZE
│   └── mcp_and_openspec_architecture.md # Deferred MCP catalog, OpenSpec tools & ECC loader
├── openspec/                # Spec-driven change proposals & design artifacts
├── tests/                   # Unit, API, agent, MCP catalog & ECC skill tests
├── .github/workflows/       # GitHub Actions CI (Ruff linter + Pytest)
├── Dockerfile               # Multi-layer Python 3.12 container image
├── docker-compose.yml       # FastAPI + PostgreSQL 16 (pgvector) orchestration
├── mcp_servers.json         # External MCP server configuration & allow-lists
├── .env.example             # Environment configuration template
└── requirements.txt         # Pinned production dependencies
```
---

## Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/CoreBit-x/NexusAI-Orchestrator
cd NexusAI-Orchestrator
```

### 2. Option A: Run with Docker Compose (FastAPI + PostgreSQL 16 / pgvector)

#### Install Docker & Docker Compose (if not installed)

* **Ubuntu / Debian:**
  ```bash
  sudo apt update
  sudo apt install -y docker.io docker-compose-v2
  sudo systemctl enable --now docker
  sudo usermod -aG docker $USER
  ```
* **Void Linux:**
  ```bash
  sudo xbps-install -S docker docker-compose
  sudo ln -s /etc/sv/docker /var/service/
  sudo usermod -aG docker $USER
  ```
*(Log out and back in after `usermod` so group permissions take effect, or prefix `docker` commands with `sudo`).*

#### Configure and Start the Stack

1. Copy the environment configuration template (optional — sensible defaults are preconfigured):
   ```bash
   cp .env.example .env
   ```

2. Build and launch the containers:
   ```bash
   docker compose up -d --build
   ```

3. Open interactive API documentation in your browser:
   * **Swagger UI:** `http://127.0.0.1:8000/docs`
   * **ReDoc:** `http://127.0.0.1:8000`

---
---

### 3. Option B: Local Development (SQLite + Local Virtual Environment)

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
4. Open interactive API documentation in your browser:
   * **Swagger UI:** `http://127.0.0.1:8000/docs`
   * **ReDoc:** `http://127.0.0.1:8000`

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

### Real-Time SSE Token Streaming (`GET /api/v1/analyze/stream`)
```bash
curl -X 'GET' \
  'http://127.0.0.1:8000/api/v1/analyze/stream?prompt=Explain%20Hybrid%20RAG%20in%20one%20sentence' \
  -H 'accept: */*'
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

### Per-Profile SLA Percentiles & FinOps Analytics (`GET /api/v1/telemetry/sla-analytics`, PostgreSQL)
```bash
curl -X 'GET' \
  'http://127.0.0' \
  -H 'accept: application/json'
```

### Execute the ReAct loop and return the final answer with full step-by-step trace. (`POST /api/v1/agent/run`)
```bash
curl -X 'POST' \
  'http://127.0.0.1:8000/api/v1/agent/run' \
  -H 'accept: */*' \
  -H 'Content-Type: application/json' \
  -d '{
  "goal": "Calculate (125 * 4) + 37 using the calculator tool.",
  "max_iterations": 5
}'
```

### Stream each reasoning/tool event in real time using Server-Sent Events (SSE). (`POST /api/v1/agent/stream`)
```bash
curl -N -X 'POST' \
  'http://127.0.0.1:8000/api/v1/agent/stream' \
  -H 'accept: text/event-stream' \
  -H 'Content-Type: application/json' \
  -d '{
  "goal": "Explain in one sentence what HTTP status 501 means.",
  "max_iterations": 5
}'
```
*(Note: The exact same JSON payload also works with the synchronous `POST /api/v1/agent/run` endpoint to return the complete trace in a single response.)*

#### Spec-Driven Task Inspection via OpenSpec (openspec_list_changes / openspec_read_change)
```bash
curl -N -X 'POST' \
  'http://127.0.0.1:8000/api/v1/agent/stream' \
  -H 'accept: text/event-stream' \
  -H 'Content-Type: application/json' \
  -d '{
    "goal": "List active OpenSpec changes and read the tasks for the first change proposal.",
    "max_iterations": 20
  }'
```
#### Live Library Documentation Lookup via Context7 MCP (discover_tools + call_mcp_tool)
```bash
curl -N -X 'POST' \
  'http://127.0.0.1:8000/api/v1/agent/stream' \
  -H 'accept: text/event-stream' \
  -H 'Content-Type: application/json' \
  -d '{
    "goal": "Discover Context7 documentation tools and query official FastAPI lifespan patterns with yield.",
    "max_iterations": 20
  }'
```
#### Live External Web Metadata Retrieval via Local Fetch MCP (fetch)
```bash
curl -N -X 'POST' \
  'http://127.0.0.1:8000/api/v1/agent/stream' \
  -H 'accept: text/event-stream' \
  -H 'Content-Type: application/json' \
  -d '{
    "goal": "Discover web fetching MCP tools and retrieve live JSON release metadata for the mcp package from https://pypi.org.",
    "max_iterations": 20
  }'
```

---

## Running Tests

The test suite uses an isolated in-memory SQLite database (`aiosqlite`), `ASGITransport`, and deterministic mock providers to verify core utilities, API endpoints, the AST math sandbox, the tool-calling agent loop (including duplicate-call blocking and SSE streaming), deferred MCP catalog discovery/allow-lists (`test_mcp_catalog.py`), and bounded ECC skill loading (`test_ecc_skills.py`) in under a second without external GPU or network dependencies:


```bash
pytest -v
```
---

## Architecture Documentation

1. [Database Architecture & Hybrid RAG Benchmarks](./docs/database_architecture.md) — ER-diagram, `pgvector` `halfvec` HNSW + bilingual EN/RU `tsvector` GIN indexing strategy, Weighted RRF fusion, and `EXPLAIN ANALYZE` metrics.
2. [Agent Loop & Tool-Calling Architecture](./docs/agent_architecture.md) — ReAct execution flow, restricted AST math evaluator (`safe_eval_math`), Hybrid RAG tool bridge, and SHA-256 loop guards.
3. [MCP Catalog, OpenSpec & ECC Skills Architecture](./docs/mcp_and_openspec_architecture.md) — Two-stage deferred MCP tool discovery (`discover_tools` / `call_mcp_tool`), `allowed_tools` allow-list enforcement, path-safe OpenSpec readers, and bounded ECC skill loading.


## License & Attribution

Copyright (c) 2026 **CoreBit-x**.  
This project is distributed under the [Proprietary Non-Commercial License with Attribution](./LICENSE):

* **Free for personal, educational, and non-commercial research use**, provided you retain the copyright notice and include a visible link to the original repository: `https://github.com/CoreBit-x/NexusAI-Orchestrator`.
* **Commercial use is strictly prohibited** without prior written consent and a separate commercial agreement from the author.
