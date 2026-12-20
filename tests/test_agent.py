from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from httpx import AsyncClient

from app.api.v1.agent import get_agent_engine
from app.domain.tools import build_default_tool_registry, safe_eval_math
from app.main import app
from app.services.agent_engine import AgentEngine


def _make_completion(
    content: str,
    tool_calls: list | None = None,
    prompt_tokens: int = 40,
    completion_tokens: int = 15
    ):
    message = SimpleNamespace(content=content, tool_calls=tool_calls or [])
    usage = SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


def test_safe_eval_math_and_syntax_guard():
    assert safe_eval_math("(120 + 30) * 2 / 5") == 60.0
    with pytest.raises(ValueError):
        safe_eval_math("__import__('os').system('ls')")
    with pytest.raises(ValueError):
        safe_eval_math("2 ** 500")


@pytest.mark.asyncio
async def test_agent_loop_tool_execution_and_duplicate_block():
    tc_1 = SimpleNamespace(
        id="call_1",
        function=SimpleNamespace(name="safe_math_calculator", arguments='{"expression": "15 * 4"}'),
    )
    tc_dup = SimpleNamespace(
        id="call_2",
        function=SimpleNamespace(name="safe_math_calculator", arguments='{"expression": "15 * 4"}'),
    )

    fake_llm = SimpleNamespace(
        get_active_model=AsyncMock(return_value="mock-agent-model"),
        clean_llm_output=lambda text: text.strip(),
        client=SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=AsyncMock(
                        side_effect=[
                            _make_completion("", tool_calls=[tc_1]),
                            _make_completion("", tool_calls=[tc_dup]),
                            _make_completion("The answer is 60."),
                        ]
                    )
                )
            )
        ),
    )

    engine = AgentEngine(llm_orchestrator=fake_llm, tool_provider=build_default_tool_registry(), max_iterations=5)
    result = await engine.run("Compute 15 * 4")

    assert result.answer == "The answer is 60."
    assert result.total_prompt_tokens == 120
    assert any(step.event_type == "tool_result" and "60" in step.content for step in result.steps)
    assert any(step.event_type == "loop_blocked" for step in result.steps)


@pytest.mark.asyncio
async def test_agent_rest_and_sse_endpoints(client: AsyncClient):
    fake_llm = SimpleNamespace(
        get_active_model=AsyncMock(return_value="mock-agent-model"),
        clean_llm_output=lambda text: text.strip(),
        client=SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=AsyncMock(return_value=_make_completion("Done without tools."))
                )
            )
        ),
    )
    app.dependency_overrides[get_agent_engine] = lambda: AgentEngine(
        llm_orchestrator=fake_llm,
        tool_provider=build_default_tool_registry(),
    )

    run_res = await client.post("/api/v1/agent/run", json={"goal": "Say done concisely"})
    assert run_res.status_code == 200
    assert run_res.json()["answer"] == "Done without tools."

    fake_llm.client.chat.completions.create = AsyncMock(return_value=_make_completion("Streamed done."))
    stream_res = await client.post("/api/v1/agent/stream", json={"goal": "Stream concise answer"})
    assert stream_res.status_code == 200
    assert "text/event-stream" in stream_res.headers["content-type"]
    assert stream_res.text.strip().endswith("data: [DONE]")
