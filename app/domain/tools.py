import ast
import json
import operator
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from app.services.rag_engine import HybridRAGEngine

_ALLOWED_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}

_ALLOWED_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def safe_eval_math(expression: str) -> float:
    """Evaluate basic arithmetic expressions via AST without eval() or exec()."""
    if len(expression) > 200:
        raise ValueError("Expression is too long (max 200 chars).")

    tree = ast.parse(expression.strip(), mode="eval")

    def _eval_node(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval_node(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BIN_OPS:
            left = _eval_node(node.left)
            right = _eval_node(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("Exponent is out of allowed range.")
            return _ALLOWED_BIN_OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY_OPS:
            return _ALLOWED_UNARY_OPS[type(node.op)](_eval_node(node.operand))
        raise ValueError(f"Unsupported syntax element: {type(node).__name__}")

    return round(_eval_node(tree), 6)


def _resolve_safe_subpath(root: Path, relative_path: str) -> Path:
    """Resolve a relative path strictly inside root, blocking traversal and symlink escapes."""
    clean_rel = relative_path.strip()
    if not clean_rel or clean_rel.startswith(("/", "\\")):
        raise ValueError("Path must be a non-empty relative path inside openspec/.")

    resolved_root = root.resolve()
    target = (resolved_root / clean_rel).resolve()
    if not target.is_relative_to(resolved_root):
        raise ValueError("Access denied: path escapes openspec directory.")
    return target


@dataclass(frozen=True)
class RegisteredTool:
    """Tool definition with Pydantic argument schema and async executor."""

    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[[BaseModel], Awaitable[str]]

    def to_openai_schema(self) -> dict[str, Any]:
        """Serialize tool definition to OpenAI-compatible function-calling format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.args_model.model_json_schema(),
            },
        }


class BaseToolProvider(ABC):
    """Strategy interface allowing local tools and future MCP servers to share one agent loop."""

    @abstractmethod
    def get_openai_tools(self) -> list[dict[str, Any]]:
        """Return OpenAI tool schemas exposed to the LLM."""

    @abstractmethod
    async def execute_tool(self, name: str, raw_arguments: str) -> str:
        """Validate arguments and execute the requested tool, returning serialized text."""


class LocalToolRegistry(BaseToolProvider):
    """In-process registry for validated Python async tools."""

    def __init__(self) -> None:
        self._tools: dict[str, RegisteredTool] = {}

    def register(
        self,
        *,
        name: str,
        description: str,
        args_model: type[BaseModel],
        handler: Callable[[BaseModel], Awaitable[str]],
    ) -> None:
        self._tools[name] = RegisteredTool(
            name=name,
            description=description,
            args_model=args_model,
            handler=handler,
        )

    def get_openai_tools(self) -> list[dict[str, Any]]:
        return [tool.to_openai_schema() for tool in self._tools.values()]

    async def execute_tool(self, name: str, raw_arguments: str) -> str:
        tool = self._tools.get(name)
        if tool is None:
            return json.dumps({"error": f"Unknown tool '{name}'."})

        try:
            payload = json.loads(raw_arguments) if raw_arguments.strip() else {}
            validated_args = tool.args_model.model_validate(payload)
            return await tool.handler(validated_args)
        except Exception as exc:
            return json.dumps({"error": f"Tool '{name}' failed: {exc}"})


class CalculatorArgs(BaseModel):
    expression: str = Field(description="Arithmetic expression using +, -, *, /, **, %, and parentheses.")


class KnowledgeSearchArgs(BaseModel):
    query: str = Field(min_length=2, max_length=500, description="Search query for the internal knowledge base.")
    top_k: int = Field(default=3, ge=1, le=10, description="Maximum number of chunks to retrieve.")


class OpenSpecListArgs(BaseModel):
    include_archived: bool = Field(
        default=False,
        description="Whether to also include archived changes from openspec/changes/archive.",
    )


class OpenSpecReadArgs(BaseModel):
    change_name: str = Field(
        min_length=1,
        max_length=120,
        description="Name of the change folder inside openspec/changes/ (e.g. 'guest-x11-mcp').",
    )
    file_path: str | None = Field(
        default=None,
        max_length=200,
        description=(
            "Optional relative file inside the change folder (e.g. 'tasks.md', 'proposal.md', 'design.md'). "
            "If omitted, returns the list of files and reads key artifacts (proposal.md, design.md, tasks.md)."
        ),
    )
    max_chars: int = Field(
        default=12000,
        ge=500,
        le=30000,
        description="Maximum total characters to return.",
    )


def build_default_tool_registry(
    rag_engine: HybridRAGEngine | None = None,
    openspec_dir: str | None = None,
) -> LocalToolRegistry:
    """Create the default tool registry with safe math, Hybrid RAG search, and read-only OpenSpec tools."""
    registry = LocalToolRegistry()

    async def _calculator_handler(args: BaseModel) -> str:
        assert isinstance(args, CalculatorArgs)
        value = safe_eval_math(args.expression)
        return json.dumps({"expression": args.expression, "result": value})

    registry.register(
        name="safe_math_calculator",
        description="Safely evaluate arithmetic expressions (addition, subtraction, multiplication, division, powers).",
        args_model=CalculatorArgs,
        handler=_calculator_handler,
    )

    if rag_engine is not None:

        async def _rag_search_handler(args: BaseModel) -> str:
            assert isinstance(args, KnowledgeSearchArgs)
            rag_response = await rag_engine.query_knowledge_base(question=args.query, top_k=args.top_k)
            chunks = [
                {
                    "source": c.source_filename,
                    "chunk_index": c.chunk_index,
                    "score": c.hybrid_score,
                    "excerpt": c.excerpt,
                }
                for c in rag_response.citations
            ]
            return json.dumps({"matches": chunks}, ensure_ascii=False)

        registry.register(
            name="search_knowledge_base",
            description="Search internal documents via Hybrid RAG (dense vector + full-text BM25/GIN).",
            args_model=KnowledgeSearchArgs,
            handler=_rag_search_handler,
        )

    if openspec_dir:
        spec_root = Path(openspec_dir)

        async def _openspec_list_handler(args: BaseModel) -> str:
            assert isinstance(args, OpenSpecListArgs)
            if not spec_root.is_dir():
                return json.dumps({"active_changes": [], "specs": [], "note": "openspec directory not found"})

            changes_dir = spec_root / "changes"
            active_changes: list[str] = []
            archived_changes: list[str] = []
            if changes_dir.is_dir():
                for entry in sorted(changes_dir.iterdir()):
                    if entry.is_dir() and not entry.name.startswith(".") and entry.name != "archive":
                        active_changes.append(entry.name)
                archive_dir = changes_dir / "archive"
                if args.include_archived and archive_dir.is_dir():
                    archived_changes = [
                        entry.name
                        for entry in sorted(archive_dir.iterdir())
                        if entry.is_dir() and not entry.name.startswith(".")
                    ]

            specs_dir = spec_root / "specs"
            specs: list[str] = []
            if specs_dir.is_dir():
                specs = [
                    str(p.relative_to(specs_dir))
                    for p in sorted(specs_dir.rglob("*.md"))
                    if p.is_file()
                ]

            result: dict[str, Any] = {
                "active_changes": active_changes,
                "specs": specs,
            }
            if args.include_archived:
                result["archived_changes"] = archived_changes
            return json.dumps(result, ensure_ascii=False)

        async def _openspec_read_handler(args: BaseModel) -> str:
            assert isinstance(args, OpenSpecReadArgs)
            if not spec_root.is_dir():
                return json.dumps({"error": "openspec directory is not mounted or does not exist."})

            change_dir = _resolve_safe_subpath(spec_root / "changes", args.change_name)
            if not change_dir.is_dir():
                return json.dumps({"error": f"Change '{args.change_name}' not found in openspec/changes/."})

            available_files = [
                str(p.relative_to(change_dir))
                for p in sorted(change_dir.rglob("*"))
                if p.is_file() and not p.name.startswith(".")
            ]

            if args.file_path:
                target_file = _resolve_safe_subpath(change_dir, args.file_path)
                if not target_file.is_file():
                    return json.dumps(
                        {
                            "error": f"File '{args.file_path}' not found in change '{args.change_name}'.",
                            "available_files": available_files,
                        },
                        ensure_ascii=False,
                    )
                text = target_file.read_text(encoding="utf-8", errors="replace")
                truncated = len(text) > args.max_chars
                return json.dumps(
                    {
                        "change": args.change_name,
                        "file": args.file_path,
                        "truncated": truncated,
                        "content": text[: args.max_chars],
                    },
                    ensure_ascii=False,
                )

            artifacts: dict[str, str] = {}
            remaining = args.max_chars
            priority_order = ["proposal.md", "design.md", "tasks.md"]
            ordered_files = [f for f in priority_order if f in available_files] + [
                f for f in available_files if f not in priority_order
            ]
            for rel_file in ordered_files:
                if remaining <= 0:
                    break
                f_path = _resolve_safe_subpath(change_dir, rel_file)
                content = f_path.read_text(encoding="utf-8", errors="replace")
                artifacts[rel_file] = content[:remaining]
                remaining -= len(artifacts[rel_file])

            return json.dumps(
                {
                    "change": args.change_name,
                    "available_files": available_files,
                    "artifacts": artifacts,
                },
                ensure_ascii=False,
            )

        registry.register(
            name="openspec_list_changes",
            description="List active OpenSpec change folders and existing specs (read-only).",
            args_model=OpenSpecListArgs,
            handler=_openspec_list_handler,
        )
        registry.register(
            name="openspec_read_change",
            description="Read proposal.md, design.md, tasks.md, or a specific file inside \
            an OpenSpec change folder (read-only).",
            args_model=OpenSpecReadArgs,
            handler=_openspec_read_handler,
        )

    return registry
