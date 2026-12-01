import pytest

from sgllm.agent.tool import (
    UnknownToolError,
    index_tools,
    make_tool,
    resolve_tool,
)
from sgllm.llm.tool import ToolCall
from sgllm.llm.tool.provider.openai import OpenAIFunction
from tests.agent.helpers import ScriptedLLM, add


def test_index_tools():
    llm = ScriptedLLM([])
    tool = make_tool(llm, add, "add", {"a": "a", "b": "b"}, "add")

    by_name = index_tools([tool])

    assert by_name == {"add": tool}


def test_index_tools_rejects_duplicate_names():
    llm = ScriptedLLM([])
    first = make_tool(llm, add, "add", {"a": "a", "b": "b"}, "add")
    second = make_tool(llm, add, "add", {"a": "a", "b": "b"}, "add")

    with pytest.raises(ValueError):
        index_tools([first, second])


def test_resolve_tool():
    llm = ScriptedLLM([])
    tool = make_tool(llm, add, "add", {"a": "a", "b": "b"}, "add")
    call = ToolCall("c1", "add", "{}")

    assert resolve_tool(call, {"add": tool}) is tool


def test_resolve_unknown_tool():
    with pytest.raises(UnknownToolError):
        resolve_tool(ToolCall("c1", "missing", "{}"), {})


def test_make_tool_uses_llm_entity_type():
    llm = ScriptedLLM([])

    tool = make_tool(llm, add, "add", {"a": "a", "b": "b"}, "add")

    assert isinstance(tool, OpenAIFunction)
    assert tool.name == "add"
