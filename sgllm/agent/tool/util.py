# util.py (agent.tool.util) 定义工具调用使用的辅助函数

from typing import Any, Callable

from sgllm.llm.tool.entity import Function, Tools, ToolCall
from sgllm.llm.tool.error import UnknownToolError
from sgllm.llm.tool.lib import ToolCallLLM


def index_tools(tools: Tools) -> dict[str, Function]:
    """按名称索引 `tools`"""

    by_name: dict[str, Function] = {}
    for tool in tools:
        if tool.name in by_name:
            raise ValueError(f"two tools are both named {tool.name!r}")
        by_name[tool.name] = tool

    return by_name


def resolve_tool(call: ToolCall, by_name: dict[str, Function]) -> Function:
    """
    `call` 所指名的工具——名称必须通过的校验，
    正如 `deserialize_params` 是参数必须通过的校验。
    """

    tool = by_name.get(call.name)
    if tool is None:
        raise UnknownToolError(call, "no such tool was offered")

    return tool


# F 即工具类型，此处等价于唯一支持类型 Function (Function Tool)
def make_tool[F: Function](
    llm: ToolCallLLM[F, Any],
    fn: Callable,
    description: str,
    param_descriptions: dict[str, str],
    name: str | None = None,
) -> F:
    """根据 ToolCallLLM 的绑定类型构造工具"""

    return llm.tool_type().from_callable(
        fn, description, param_descriptions, name
    )
