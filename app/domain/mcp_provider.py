import asyncio
import json
import os
import re
from contextlib import AsyncExitStack
from dataclasses import dataclass
from typing import Any, Literal

import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client import streamable_http as _streamable_http_mod
from mcp.client.stdio import stdio_client
from pydantic import BaseModel, Field

from app.domain.tools import BaseToolProvider

_ENV_PLACEHOLDER_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_TOKEN_RE = re.compile(r"[a-zA-Zа-яА-ЯёЁ0-9]+")


def _expand_env_value(value: str) -> str:
    return _ENV_PLACEHOLDER_RE.sub(lambda match: os.environ.get(match.group(1), ""), value)


def _tokenize(text: str) -> set[str]:
    return {tok.lower() for tok in _TOKEN_RE.findall(text) if len(tok) >= 2}


class MCPServerConfig(BaseModel):
    """Unified config compatible with stdio and Streamable HTTP entries from mcp.json."""

    name: str
    transport: Literal["stdio", "http"]
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    cwd: str | None = None
    url: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)
    allowed_tools: set[str] | None = None
    namespace_prefix: bool = False


class MCPToolProvider(BaseToolProvider):
    """Connects any stdio or Streamable HTTP MCP server to AgentEngine."""

    def __init__(self, config: MCPServerConfig) -> None:
        self.config = config
        self._stack = AsyncExitStack()
        self._session: ClientSession | None = None
        self._openai_tools: list[dict[str, Any]] = []
        self._exposed_to_remote_name: dict[str, str] = {}

    async def __aenter__(self) -> "MCPToolProvider":
        await self.connect()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    async def connect(self) -> None:
        if self.config.transport == "stdio":
            if not self.config.command:
                raise ValueError(f"MCP server '{self.config.name}' requires 'command' for stdio transport.")
            merged_env = {
                **os.environ,
                **{k: _expand_env_value(v) for k, v in self.config.env.items()},
            }
            params = StdioServerParameters(
                command=self.config.command,
                args=[_expand_env_value(arg) for arg in self.config.args],
                env=merged_env,
                cwd=self.config.cwd,
            )
            read_stream, write_stream = await self._stack.enter_async_context(stdio_client(params))
        else:
            if not self.config.url:
                raise ValueError(f"MCP server '{self.config.name}' requires 'url' for http transport.")
            resolved_headers = {k: _expand_env_value(v) for k, v in self.config.headers.items()}
            resolved_url = _expand_env_value(self.config.url)

            modern_client = getattr(_streamable_http_mod, "streamable_http_client", None)
            if modern_client is not None:
                try:
                    import httpx2 as _http_lib
                except ImportError:
                    _http_lib = httpx

                http_client = await self._stack.enter_async_context(
                    _http_lib.AsyncClient(
                        headers=resolved_headers,
                        timeout=_http_lib.Timeout(30.0, read=120.0),
                    )
                )
                read_stream, write_stream, *_ = await self._stack.enter_async_context(
                    modern_client(url=resolved_url, http_client=http_client)
                )
            else:
                legacy_client = _streamable_http_mod.streamablehttp_client
                read_stream, write_stream, *_ = await self._stack.enter_async_context(
                    legacy_client(url=resolved_url, headers=resolved_headers)
                )

        self._session = await self._stack.enter_async_context(ClientSession(read_stream, write_stream))
        await self._session.initialize()
        await self.refresh_tools()


    async def refresh_tools(self) -> None:
        if self._session is None:
            raise RuntimeError(f"MCP server '{self.config.name}' is not connected.")

        response = await self._session.list_tools()
        self._openai_tools = []
        self._exposed_to_remote_name = {}

        for tool in response.tools:
            if self.config.allowed_tools is not None and tool.name not in self.config.allowed_tools:
                continue

            exposed_name = f"{self.config.name}__{tool.name}" if self.config.namespace_prefix else tool.name
            schema = (
                getattr(tool, "input_schema", None)
                or getattr(tool, "inputSchema", None)
                or {"type": "object", "properties": {}}
            )
            self._exposed_to_remote_name[exposed_name] = tool.name
            self._openai_tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": exposed_name,
                        "description": tool.description or f"MCP tool {tool.name} from {self.config.name}",
                        "parameters": schema,
                    },
                }
            )

    def get_openai_tools(self) -> list[dict[str, Any]]:
        return list(self._openai_tools)

    async def execute_tool(self, name: str, raw_arguments: str) -> str:
        if self._session is None:
            return json.dumps({"error": f"MCP server '{self.config.name}' is disconnected."})

        remote_name = self._exposed_to_remote_name.get(name)
        if remote_name is None:
            return json.dumps({"error": f"Unknown MCP tool '{name}' on server '{self.config.name}'."})

        try:
            args = json.loads(raw_arguments) if raw_arguments.strip() else {}
            if not isinstance(args, dict):
                return json.dumps({"error": "Tool arguments must decode to a JSON object."})

            try:
                result = await self._session.call_tool(remote_name, arguments=args)
            except Exception as call_exc:
                err_msg = str(call_exc)
                if not any(marker in err_msg for marker in (
                    "Session not found",
                    "404",
                    "ClosedResourceError",
                    "EndOfStream"
                    )):
                    raise
                await self.close()
                await self.connect()
                result = await self._session.call_tool(remote_name, arguments=args)

            blocks = [
                getattr(item, "text", None) or json.dumps(item.model_dump(), ensure_ascii=False)
                for item in result.content
            ]
            is_error = bool(getattr(result, "is_error", getattr(result, "isError", False)))
            return json.dumps(
                {"server": self.config.name, "tool": remote_name, "is_error": is_error, "content": blocks},
                ensure_ascii=False,
            )
        except Exception as exc:
            return json.dumps({"error": f"MCP tool '{name}' failed: {exc}"}, ensure_ascii=False)



    async def close(self) -> None:
        await self._stack.aclose()
        self._session = None


def load_mcp_configs_from_file(path: str) -> list[MCPServerConfig]:
    """Parse standard {"mcpServers": {...}} files such as ECC's mcp-configs/mcp-servers.json."""
    with open(path, encoding="utf-8") as handle:
        raw = json.load(handle)

    servers = raw.get("mcpServers", raw)
    configs: list[MCPServerConfig] = []
    for name, entry in servers.items():
        if "url" in entry:
            configs.append(
                MCPServerConfig(
                    name=name,
                    transport="http",
                    url=entry["url"],
                    headers=entry.get("headers", {}),
                    allowed_tools=set(entry["allowed_tools"]) if "allowed_tools" in entry else None,
                    namespace_prefix=bool(entry.get("namespace_prefix", False)),
                )
            )
        elif "command" in entry:
            configs.append(
                MCPServerConfig(
                    name=name,
                    transport="stdio",
                    command=entry["command"],
                    args=entry.get("args", []),
                    env=entry.get("env", {}),
                    cwd=entry.get("cwd"),
                    allowed_tools=set(entry["allowed_tools"]) if "allowed_tools" in entry else None,
                    namespace_prefix=bool(entry.get("namespace_prefix", False)),
                )
            )
    return configs


class CompositeToolProvider(BaseToolProvider):
    """Combines LocalToolRegistry and any number of MCPToolProvider instances behind one contract."""

    def __init__(self, providers: list[BaseToolProvider]) -> None:
        self._providers = providers
        self._route: dict[str, BaseToolProvider] = {}
        for provider in providers:
            for schema in provider.get_openai_tools():
                fn_name = schema["function"]["name"]
                if fn_name in self._route:
                    raise ValueError(
                        f"Duplicate tool name '{fn_name}'. Enable namespace_prefix=True on conflicting MCP servers."
                    )
                self._route[fn_name] = provider

    def get_openai_tools(self) -> list[dict[str, Any]]:
        merged: list[dict[str, Any]] = []
        for provider in self._providers:
            merged.extend(provider.get_openai_tools())
        return merged

    async def execute_tool(self, name: str, raw_arguments: str) -> str:
        provider = self._route.get(name)
        if provider is None:
            return json.dumps({"error": f"Unknown tool '{name}'."})
        return await provider.execute_tool(name, raw_arguments)


@dataclass(frozen=True, slots=True)
class CatalogEntry:
    server: str
    tool_name: str
    description: str
    parameters: dict[str, Any]
    timeout_seconds: float
    search_tokens: frozenset[str]


class ToolCatalog:
    """Permission-first registry of external MCP tools indexed for lazy discovery."""

    def __init__(
        self,
        disallowed_tools: set[str] | None = None,
        max_output_chars: int = 8000,
    ) -> None:
        self._disallowed = {name.lower() for name in (disallowed_tools or set())}
        self._max_output_chars = max_output_chars
        self._entries: dict[tuple[str, str], CatalogEntry] = {}
        self._backends: dict[str, BaseToolProvider] = {}

    def register_backend(
        self,
        server: str,
        provider: BaseToolProvider,
        *,
        allowed_tools: set[str] | None = None,
        timeout_seconds: float = 20.0,
    ) -> None:
        """Filter tools by allow/deny policy BEFORE adding them to the searchable index."""
        allow_lower = {name.lower() for name in allowed_tools} if allowed_tools is not None else None
        self._backends[server] = provider

        for schema in provider.get_openai_tools():
            fn = schema.get("function", {})
            tool_name = fn.get("name", "")
            low = tool_name.lower()
            full_key = f"{server}:{low}"

            if low in self._disallowed or full_key in self._disallowed:
                continue
            if allow_lower is not None and low not in allow_lower:
                continue

            description = fn.get("description") or ""
            tokens = frozenset(_tokenize(f"{server} {tool_name.replace('_', ' ').replace('-', ' ')} {description}"))
            self._entries[(server, tool_name)] = CatalogEntry(
                server=server,
                tool_name=tool_name,
                description=description,
                parameters=fn.get("parameters") or {"type": "object", "properties": {}},
                timeout_seconds=timeout_seconds,
                search_tokens=tokens,
            )

    def search(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        query_tokens = _tokenize(query)
        bounded_limit = max(1, min(limit, 10))
        scored: list[tuple[int, CatalogEntry]] = []

        for entry in self._entries.values():
            score = len(query_tokens & entry.search_tokens) if query_tokens else 1
            if score > 0:
                scored.append((score, entry))

        scored.sort(key=lambda pair: (-pair[0], pair[1].server, pair[1].tool_name))
        return [
            {
                "server": entry.server,
                "tool": entry.tool_name,
                "description": entry.description,
                "parameters": entry.parameters,
            }
            for _, entry in scored[:bounded_limit]
        ]

    async def invoke(self, server: str, tool: str, arguments: dict[str, Any]) -> str:
        entry = self._entries.get((server, tool))
        backend = self._backends.get(server)
        if entry is None or backend is None:
            return json.dumps({"error": f"Tool '{server}:{tool}' is not available in allowed catalog."})

        raw_args = json.dumps(arguments, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        try:
            raw_output = await asyncio.wait_for(
                backend.execute_tool(tool, raw_args),
                timeout=entry.timeout_seconds,
            )
        except TimeoutError:
            return json.dumps({"error": f"Tool '{server}:{tool}' timed out after {entry.timeout_seconds}s."})

        if len(raw_output) > self._max_output_chars:
            omitted = len(raw_output) - self._max_output_chars
            return (
                f"{raw_output[:self._max_output_chars]}\n"
                f"... [truncated {omitted} chars; refine query or line range]"
            )
        return raw_output


class DeferredMCPToolProvider(BaseToolProvider):
    """Exposes any number of cataloged MCP servers through 2 constant-size meta-tools."""

    def __init__(self, catalog: ToolCatalog) -> None:
        self._catalog = catalog

    def get_openai_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "discover_tools",
                    "description": "Search external MCP tools by keyword and return matching JSON schemas.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Keywords, e.g. 'fastapi docs' or 'grep code'."},
                            "limit": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5},
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "call_mcp_tool",
                    "description": "Invoke an external MCP tool previously found via discover_tools.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "server": {"type": "string"},
                            "tool": {"type": "string"},
                            "arguments": {"type": "object", "default": {}},
                        },
                        "required": ["server", "tool"],
                    },
                },
            },
        ]

    async def execute_tool(self, name: str, raw_arguments: str) -> str:
        try:
            payload = json.loads(raw_arguments) if raw_arguments.strip() else {}
        except json.JSONDecodeError as exc:
            return json.dumps({"error": f"Invalid JSON arguments: {exc}"})

        if name == "discover_tools":
            matches = self._catalog.search(
                query=str(payload.get("query", "")),
                limit=int(payload.get("limit", 5)),
            )
            return json.dumps({"matches": matches, "count": len(matches)}, ensure_ascii=False)

        if name == "call_mcp_tool":
            server = str(payload.get("server", ""))
            tool = str(payload.get("tool", ""))
            args = payload.get("arguments") or {}
            if not isinstance(args, dict):
                return json.dumps({"error": "'arguments' must be a JSON object."})
            return await self._catalog.invoke(server=server, tool=tool, arguments=args)

        return json.dumps({"error": f"Unknown meta-tool '{name}'."})
