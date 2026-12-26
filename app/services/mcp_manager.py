import logging
from pathlib import Path

from app.domain.mcp_provider import (
    DeferredMCPToolProvider,
    MCPToolProvider,
    ToolCatalog,
    load_mcp_configs_from_file,
)

logger = logging.getLogger(__name__)


class MCPCatalogManager:
    """Owns long-lived MCP sessions across FastAPI lifespan with per-server fault isolation."""

    def __init__(
        self,
        config_path: str | None,
        *,
        disallowed_tools: set[str] | None = None,
        max_output_chars: int = 8000,
        per_tool_timeout_seconds: float = 20.0,
    ) -> None:
        self._config_path = config_path
        self._per_tool_timeout = per_tool_timeout_seconds
        self.catalog = ToolCatalog(
            disallowed_tools=disallowed_tools,
            max_output_chars=max_output_chars,
        )
        self._active_providers: list[MCPToolProvider] = []

    async def startup(self) -> None:
        if not self._config_path or not Path(self._config_path).is_file():
            return

        try:
            configs = load_mcp_configs_from_file(self._config_path)
        except Exception as exc:
            logger.warning("Skipping invalid MCP config '%s': %s", self._config_path, exc)
            return

        for cfg in configs:
            provider = MCPToolProvider(cfg)
            try:
                await provider.connect()
            except (KeyboardInterrupt, SystemExit):
                raise
            except BaseException as exc:
                try:
                    await provider.close()
                except BaseException:
                    pass
                logger.warning("Skipping MCP server '%s' due to startup error: %s", cfg.name, exc)
                continue

            self._active_providers.append(provider)
            self.catalog.register_backend(
                server=cfg.name,
                provider=provider,
                allowed_tools=cfg.allowed_tools,
                timeout_seconds=self._per_tool_timeout,
            )

    def build_deferred_provider(self) -> DeferredMCPToolProvider | None:
        if not self._active_providers:
            return None
        return DeferredMCPToolProvider(self.catalog)

    async def shutdown(self) -> None:
        for provider in reversed(self._active_providers):
            try:
                await provider.close()
            except Exception as exc:
                logger.warning("Error closing MCP server '%s': %s", provider.config.name, exc)
        self._active_providers.clear()
