# Design Constraints
- Must use Context7 (`resolve-library-id` + `query-docs`) for FastAPI and MCP Python SDK documentation rather than guessing APIs.
- Must use `fetch` (`raw=true`) to query live JSON metadata from PyPI (`https://pypi.org`).
- Keep code snippets concise, typed (Python 3.12+), and ready for production.
