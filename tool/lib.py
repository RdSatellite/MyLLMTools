# lib.py (tool.lib) 定义 Tool Calling 需要的若干工具函数

from dataclasses import dataclass
from typing import Any, Self

import json

from llm.tool.entity import Function, Tools, ToolCall
from llm.tool.error import ToolCallError, ToolParamError, UnknownToolError
from llm.tool.lib import ToolCallDecision, ToolCallLLM, ToolCallReq
from llm.tool.util import json_type_matches
from message import BaseMessage, MessagesBuilder


@dataclass
class ToolRunContext:
    """
    ToolRunContext 承载一次工具调用任务使用的运行上下文

    中间结果也会被保存在 ToolRunContext 中，例如，模型的回答会被写入到 history 中
    """

    history: list[BaseMessage]

    @classmethod
    def default(cls) -> Self:
        """获取默认的 ToolRunContext"""
        return cls(history=[])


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
    fn,
    description: str,
    param_descriptions: dict[str, str],
    name: str | None = None,
) -> F:
    """根据 ToolCallLLM 的绑定类型构造工具"""
    return llm.tool_type.from_callable(
        fn, description, param_descriptions, name
    )


def decide_callings[F: Function, C: ToolCall](
    llm: ToolCallLLM[F, C],
    tools: list[F],
    ctx: ToolRunContext,
) -> ToolCallDecision[C]:
    """
    通过 provider 发起工具调用决策，并把本轮的 assistant 消息写入 ctx.history。

    Args:
        llm: 能够处理 Tool Call 的 LLM Client。
        tools: 本轮可用的工具。
        ctx: 运行上下文，其 history 作为输入并被更新。

    Returns:
        ToolCallDecision: 模型本轮的决策结果。
    """
    req: ToolCallReq[F] = {
        "messages": ctx.history,
        "tools": tools,
    }
    decision = llm.decide_callings(req)

    if decision.calls:
        ctx.history[:] = (
            MessagesBuilder.from_messages(ctx.history)
            .ai_calls(
                [call.to_dict() for call in decision.calls],
                content = decision.content or None,
            )
            .build()
        )
    else:
        ctx.history[:] = (
            MessagesBuilder.from_messages(ctx.history)
            .ai(decision.content)
            .build()
        )

    return decision


def execute(
    tool: Function,
    call: ToolCall,
    ctx: ToolRunContext
) -> Any:
    """
    执行一个名称与参数均已通过校验的调用。

    同时会更新 ToolRunContext。
    """

    try:
        args = deserialize_params(call, tool)
        result = tool(args)
        content = tool.content_of(result)
    except ToolCallError as exc:
        content = f"Error: {exc}"
    except Exception as exc:
        content = f"Error: the tool raised {type(exc).__name__}: {exc}"

    ctx.history[:] = (
        MessagesBuilder.from_messages(ctx.history)
        .tool(call.id, content)
        .build()
    )

    return content


def deserialize_params(call: ToolCall, tool: Function) -> dict[str, Any]:
    """将工具调用的原始 JSON 参数转换为经过校验的 Python 参数。"""
    try:
        raw = json.loads(call.arguments)    # 实际上这里已基本完成转换。
    except json.JSONDecodeError as exc:
        raise ToolParamError(call, f"arguments are not valid JSON: {exc}") from exc

    # 防止返回 "[]" 形式的 JSON（正常应为 "{}"）。
    if not isinstance(raw, dict):
        raise ToolParamError(
            call, f"arguments must be a JSON object, got {type(raw).__name__}"
        )

    schema = tool.parameters.properties

    unknown = sorted(set(raw) - set(schema))
    if unknown:
        raise ToolParamError(call, f"unknown parameter(s) {unknown}")

    missing = sorted(set(tool.parameters.required) - set(raw))
    if missing:
        raise ToolParamError(call, f"missing required parameter(s) {missing}")

    for name, value in raw.items():
        expected = schema[name].type
        if not json_type_matches(expected, value):
            raise ToolParamError(
                call,
                f"parameter {name!r} expects {expected}, "
                f"got {type(value).__name__}: {value!r}",
            )

    return raw
