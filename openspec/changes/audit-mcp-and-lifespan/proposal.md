# Proposal: Multi-Source MCP & FastAPI Lifespan Design Report

## Why
Before building the isolated code sandbox MCP server, we need a verified implementation blueprint combining official FastAPI lifespan patterns, current Python MCP SDK server patterns, and live external release metadata.

## What Changes
- Produce a structured technical design note (without modifying files on disk) covering FastAPI `lifespan` dependencies and `MCPServer` streamable-http setup.
- Verify the latest published version of the `mcp` Python package from PyPI.
