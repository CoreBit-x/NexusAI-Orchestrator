import json
import sys
from contextlib import asynccontextmanager
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.server.mcpserver import MCPServer

_session: ClientSession | None = None


@asynccontextmanager
async def _lifespan(_server: MCPServer):
    global _session
    params = StdioServerParameters(
        command=sys.executable,
        args=[
            "-m",
            "mcp_server_fetch",
            "--ignore-robots-txt",
            "--user-agent=Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36",
        ],
    )
    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            _session = session
            try:
                yield
            finally:
                _session = None


mcp = MCPServer("fetch-bridge", lifespan=_lifespan)


@mcp.tool()
async def fetch(
    url: str,
    max_length: int = 5000,
    start_index: int = 0,
    raw: bool = False,
) -> str:
    """Fetch a URL from the internet and extract its contents as markdown."""
    if _session is None:
        return json.dumps({"error": "fetch backend is not initialized"})
    res = await _session.call_tool(
        "fetch",
        arguments={"url": url, "max_length": max_length, "start_index": start_index, "raw": raw},
    )
    parts: list[Any] = [getattr(item, "text", None) or str(item) for item in res.content]
    return "\n".join(parts)


if __name__ == "__main__":
    mcp.run(transport="streamable-http", host="0.0.0.0", port=9101)
