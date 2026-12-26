# MCP Catalog, OpenSpec & ECC Skills Architecture

## 1. Overview

In **v2.3.0**, **NexusAI Orchestrator** extends its deterministic `AgentEngine` ReAct loop with external **Model Context Protocol (MCP)** tool servers, **OpenSpec** change-specification readers, and **ECC Instruction Skills** without inflating the LLM prompt context window.

Execution flow inside the agent runtime:

    AgentEngine (ReAct Loop)
          │
          ▼
    CompositeToolProvider
      ├──► LocalToolRegistry (safe_eval_math, rag_search, openspec_*)
      └──► DeferredMCPToolProvider (discover_tools, call_mcp_tool)
                 │
                 ▼
            ToolCatalog (Keyword Search Index & Allow-List Enforcement)
                 │
                 ▼
         MCPCatalogManager (FastAPI Lifespan Lifecycle)
                 │
                 ▼
      External MCP Servers (Streamable HTTP via mcp_servers.json)

---

## 2. Taxonomy of Agent Extensions & Context Budget

To prevent confusion between built-in Python tools, cloud API-based MCP servers, self-hosted local MCP bridges, and static/spec context loaders, NexusAI separates extensions into four distinct tiers:

| Extension Tier | Execution & Transport | Context Window Strategy | Included Examples |
| :--- | :--- | :--- | :--- |
| **Built-in Local Tools** (`LocalToolRegistry`) | In-process Python (`app/domain/tools.py`) | Always registered; lightweight schemas | `safe_eval_math`, `rag_search`, `openspec_*` |
| **Cloud / API MCP Servers** (`mcp_servers.json`) | Remote Streamable HTTP + `Bearer` token from `.env` | **Deferred Discovery** (`discover_tools` / `call_mcp_tool`) | `context7` (`resolve-library-id`, `query-docs`) |
| **Self-Hosted Local MCP Servers** | Separate local process (`scripts/fetch_mcp_bridge.py` on `:9101` via `host.docker.internal`) | **Deferred Discovery** (`discover_tools` / `call_mcp_tool`) | `fetch` (`stdio`-to-HTTP bridge over `mcp-server-fetch`) |
| **Specs & Skill Context** (`OpenSpec` / `ECC`) | Read-only filesystem (`OPENSPEC_DIR`, `ECC_ROOT`) | On-demand reads + `max_total_chars` budget (`8000` chars) & frontmatter stripping | `proposal.md`, `design.md`, `tasks.md`, ECC skills |

---

## 3. Deferred MCP Tool Loading (`app/domain/mcp_provider.py`)

Exposing dozens of external MCP tool JSON schemas on every LLM turn consumes context tokens and degrades tool-selection accuracy on local inference models (`llama.cpp` / `vLLM`). NexusAI solves this with a two-stage **Deferred Discovery** pattern:

1. **`MCPCatalogManager` (`app/services/mcp_manager.py`):**
   - Initializes during FastAPI `lifespan` startup (`app/main.py`) from `MCP_SERVERS_CONFIG` (`/app/mcp_servers.json`).
   - Expands environment placeholders (`${CONTEXT7_API_KEY}`) via `_expand_env_value` so secrets remain outside version control.
   - Connects to configured servers via `MCPToolProvider` (Streamable HTTP) and registers tool metadata into `ToolCatalog`.
   - Isolates startup failures per server (including `anyio` cancel-scope errors) so an unreachable MCP server logs a warning and is skipped without blocking FastAPI startup.
   - Gracefully closes all client sessions during application shutdown.

2. **`ToolCatalog` & Allow-List Filtering:**
   - Indexes registered tools (`CatalogEntry`) using tokenized names and descriptions (`_tokenize`).
   - Enforces per-server `allowed_tools` allow-lists from `MCPServerConfig` so unapproved external tools cannot be discovered or invoked.

3. **`DeferredMCPToolProvider`:**
   - Attaches to the agent's `CompositeToolProvider` (`attach_deferred_mcp` in `app/api/v1/agent.py`) and exposes only **two** lightweight meta-tools to the LLM:
     - `discover_tools(query, limit)`: Searches `ToolCatalog` and returns matching `(server, tool, description, input_schema)` definitions on demand.
     - `call_mcp_tool(server, tool, arguments)`: Executes the discovered tool through `ToolCatalog.invoke()` after verifying allow-list permissions.

---

## 4. OpenSpec Integration (`app/domain/tools.py`)

To support spec-driven engineering workflows, `build_default_tool_registry` registers read-only specification tools backed by `OPENSPEC_DIR` (`/app/openspec`):

- **`openspec_list_changes` (`OpenSpecListArgs`):** Lists active change proposals inside `openspec/changes/`.
- **`openspec_read_change` (`OpenSpecReadArgs`):** Reads `proposal.md`, `design.md`, and `tasks.md` for a target change slug.
- **Path Traversal Protection:** All file lookups pass through `_resolve_safe_subpath(root, relative_path)`, blocking `..` escapes or symlink traversal outside `OPENSPEC_DIR`.

---

## 5. ECC Instruction Loader (`app/domain/ecc_skills.py`)

`ECCInstructionLoader` provides bounded, cached loading of modular engineering skill guidelines:

- **Frontmatter Stripping (`_strip_yaml_frontmatter`):** Removes YAML metadata headers so only actionable instructions reach the prompt.
- **Clean Context Budgeting (`_truncate_cleanly`):** Enforces `max_total_chars` (default `8000`) at clean line and paragraph boundaries to prevent context overflow.
- **In-Memory Caching (`_read_cached`):** Caches parsed skill files across requests for zero disk overhead.

---

## 6. Configuration Reference (`mcp_servers.json`)

NexusAI supports combining local self-hosted MCP servers (reachable from Docker via `host.docker.internal`) with remote Streamable HTTP MCP endpoints:

    {
      "mcpServers": {
        "fetch": {
          "url": "http://host.docker.internal:9101/mcp",
          "allowed_tools": [
            "fetch"
          ]
        },
        "context7": {
          "url": "https://mcp.context7.com/mcp",
          "headers": {
            "Authorization": "Bearer ${CONTEXT7_API_KEY}"
          },
          "allowed_tools": [
            "resolve-library-id",
            "query-docs"
          ]
        }
      }
    }

## 7. Local `fetch` MCP Bridge (`scripts/fetch_mcp_bridge.py`)

`NexusAI Orchestrator` acts as a pure Streamable HTTP MCP client and does not bundle external server packages inside the core `requirements.txt`. To run the local `fetch` tool referenced in `mcp_servers.json`, install the optional `mcp-server-fetch` package and launch the included `stdio`-to-`streamable-http` bridge in a **separate terminal** on port `9101` before starting the main API server:

```bash
pip install mcp-server-fetch
python scripts/fetch_mcp_bridge.py
```