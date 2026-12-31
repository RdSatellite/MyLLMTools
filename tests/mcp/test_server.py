import asyncio

from mcp import Client

from sgllm.llm.tool import ToolCall
from sgllm.llm.tool.error import ToolCallError
from sgllm.llm.tool.provider.openai import OpenAIFunction
from sgllm.mcp.server import build_server, function_to_tool


def add(a: int, b: int) -> int:
    return a + b


def boom() -> str:
    raise ToolCallError(ToolCall("c1", "boom", "{}"), "bad call")


def crash() -> str:
    raise RuntimeError("oops")


def make_tools():
    return [
        OpenAIFunction.from_callable(
            add, "add two ints", {"a": "first", "b": "second"}, tool_name="add"
        ),
        OpenAIFunction.from_callable(boom, "always fails", {}, tool_name="boom"),
        OpenAIFunction.from_callable(crash, "raises runtime", {}, tool_name="crash"),
    ]


def list_tools(server):
    async def _run():
        async with Client(server) as client:
            return await client.list_tools()

    return asyncio.run(_run())


def call_tool(server, name: str, arguments: dict | None = None):
    async def _run():
        async with Client(server) as client:
            return await client.call_tool(name, arguments)

    return asyncio.run(_run())


def test_function_to_tool_schema():
    tool = function_to_tool(make_tools()[0])

    assert tool.name == "add"
    assert tool.description == "add two ints"
    assert tool.input_schema == {
        "type": "object",
        "properties": {
            "a": {"type": "integer", "description": "first"},
            "b": {"type": "integer", "description": "second"},
        },
        "required": ["a", "b"],
    }


def test_list_tools():
    result = list_tools(build_server(make_tools()))

    assert [t.name for t in result.tools] == ["add", "boom", "crash"]
    assert result.tools[0].description == "add two ints"


def test_call_tool_success():
    result = call_tool(build_server(make_tools()), "add", {"a": 2, "b": 3})

    assert result.is_error is False
    assert result.content[0].text == "5"


def test_call_tool_unknown():
    result = call_tool(build_server(make_tools()), "missing", {})

    assert result.is_error is True
    assert "unknown tool" in result.content[0].text


def test_call_tool_tool_call_error():
    result = call_tool(build_server(make_tools()), "boom", {})

    assert result.is_error is True
    assert result.content[0].text.startswith("Error:")
    assert "bad call" in result.content[0].text


def test_call_tool_runtime_error():
    result = call_tool(build_server(make_tools()), "crash", {})

    assert result.is_error is True
    assert "the tool raised RuntimeError: oops" in result.content[0].text


def test_call_tool_missing_argument():
    result = call_tool(build_server(make_tools()), "add", {"a": 1})

    assert result.is_error is True
    assert "the tool raised TypeError" in result.content[0].text
