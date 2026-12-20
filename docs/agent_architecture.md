# Autonomous Agent Architecture & Tool Execution Safety

## Overview
NexusAI Orchestrator implements a native, dependency-free **ReAct / Tool-Calling Agent Loop** (`AgentEngine` in `app/services/agent_engine.py`) backed by an `AsyncGenerator` (`stream_run()`). Both API interfaces reuse this single execution core without duplicating loop logic:

* **`POST /api/v1/agent/stream` (SSE):** Streams typed `AgentStepEvent` payloads as each step completes, terminated by `data: [DONE]`.
* **`POST /api/v1/agent/run` (REST JSON):** Consumes the same generator into an aggregated `AgentRunResult` with full step trace, latency, and token totals.

## Execution Flow

```mermaid
flowchart TD
    Client([HTTP Client / Swagger UI]) --> Auth[verify_access_and_rate_limit]
    Auth --> API["POST /api/v1/agent/run | /stream"]
    API --> Guard[PromptGuardrails.validate_user_input]
    Guard --> Loop["AgentEngine.stream_run (step 1..max_iterations)"]
    Loop --> LLM[(OpenAI-Compatible LLM)]
    LLM -->|No tool_calls| Done([final_answer])
    LLM -->|tool_calls| Dedup{SHA-256 fingerprint in seen_calls?}
    Dedup -->|Yes| Blocked[Emit loop_blocked & instruct LLM to finalize]
    Dedup -->|No| Exec[BaseToolProvider.execute_tool]
    Exec --> Wrap["Wrap output in <context_data>"]
    Blocked --> Loop
    Wrap --> Loop
```

## Key Engineering & Safety Decisions


### 1. Swappable Tool Provider Interface (BaseToolProvider)

app/domain/tools.py defines an abstract contract (get_openai_tools and async execute_tool). LocalToolRegistry registers Pydantic-validated in-process tools today (safe_math_calculator and search_knowledge_base), allowing future external MCP servers to plug into the same loop via a new provider implementation.

### 2. AST-Based Math Sandbox (safe_eval_math)

Instead of eval() or exec(), arithmetic expressions are parsed with ast.parse(..., mode="eval"), capped at 200 characters, and evaluated recursively against an explicit allowlist of binary (+, -, *, /, **, %) and unary (+, -) operators mapped to Python's operator module, excluding bool literals and capping exponents at abs(right) <= 100.

### 3. Loop Protection, Indirect Injection Isolation & Token Accounting

• Iteration cap: max_iterations defaults to 5 and is bounded to 1..10 (max_iterations_reached stops runaway loops).
• Duplicate-call guard: Each (tool_name, raw_args) call is hashed with hashlib.sha256; repeated identical calls emit loop_blocked instead of re-executing the tool.
• Context isolation: Tool outputs are wrapped in <context_data>...</context_data> tags before being appended as role: "tool" messages.
• Accurate FinOps totals: When one LLM turn emits multiple tool_calls, LLM latency and token counts are attached only to the first emitted tool_call event (idx == 0) so summing across steps never double-counts usage.