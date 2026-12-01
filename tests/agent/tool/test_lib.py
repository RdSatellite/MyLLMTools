from sgllm.agent.tool import (
    ToolCallContext,
    decide_callings,
    execute,
    make_tool,
)
from sgllm.llm.tool import ToolCall
from sgllm.llm.tool.provider.openai import OpenAIToolCall
from sgllm.message import ToolCallMessage, ToolMessage
from tests.agent.helpers import ScriptedLLM, add, prose, tool_calls


def test_decide_callings_writes_assistant_message():
    llm = ScriptedLLM([prose("hello")])
    ctx = ToolCallContext.default()

    decision = decide_callings(llm, [], ctx)

    assert decision.content == "hello"
    assert ctx.history[-1].role == "assistant"
    assert ctx.history[-1].content == "hello"
    assert llm.requests[0]["tools"] == []


def test_decide_callings_writes_tool_call_message():
    llm = ScriptedLLM([tool_calls(("c1", "add", '{"a": 1, "b": 2}'))])
    ctx = ToolCallContext.default()

    decide_callings(llm, [], ctx)

    message = ctx.history[-1]
    assert isinstance(message, ToolCallMessage)
    assert message.tool_calls[0]["id"] == "c1"


def test_execute_success():
    llm = ScriptedLLM([])
    tool = make_tool(llm, add, "add", {"a": "a", "b": "b"}, "add")
    call = OpenAIToolCall("c1", "add", '{"a": 2, "b": 3}')
    ctx = ToolCallContext.default()

    result = execute(tool, call, ctx)

    assert result == "5"
    assert isinstance(ctx.history[-1], ToolMessage)
    assert ctx.history[-1].content == "5"


def test_execute_invalid_params():
    llm = ScriptedLLM([])
    tool = make_tool(llm, add, "add", {"a": "a", "b": "b"}, "add")
    call = OpenAIToolCall("c1", "add", "not json")
    ctx = ToolCallContext.default()

    result = execute(tool, call, ctx)

    assert result.startswith("Error:")
    assert "not valid JSON" in result


def test_execute_tool_exception():
    def boom(a: int) -> int:
        raise ValueError("boom")

    llm = ScriptedLLM([])
    tool = make_tool(llm, boom, "boom", {"a": "a"}, "boom")
    call = OpenAIToolCall("c1", "boom", '{"a": 1}')
    ctx = ToolCallContext.default()

    result = execute(tool, call, ctx)

    assert result == "Error: the tool raised ValueError: boom"


def test_execute_missing_param():
    llm = ScriptedLLM([])
    tool = make_tool(llm, add, "add", {"a": "a", "b": "b"}, "add")
    call = OpenAIToolCall("c1", "add", "{}")
    ctx = ToolCallContext.default()

    result = execute(tool, call, ctx)

    assert "missing required parameter" in result
