import ast
import json
import operator
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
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


def build_default_tool_registry(rag_engine: HybridRAGEngine | None = None) -> LocalToolRegistry:
    """Create the default tool registry with safe math calculation and optional Hybrid RAG search."""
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

    return registry
