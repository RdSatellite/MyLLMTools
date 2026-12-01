# lib.py (agent.tool.lib) 定义需要导出的工具调用元语

from typing import Any

from sgllm.llm.tool.entity import Function, ToolCall
from sgllm.llm.tool.error import ToolCallError
from sgllm.llm.tool.lib import ToolCallDecision, ToolCallLLM, ToolCallReq
from sgllm.llm.tool import deserialize_params
from sgllm.message import MessagesBuilder

from .context import ToolCallContext


def decide_callings[F: Function, C: ToolCall](
    llm: ToolCallLLM[F, C],
    tools: list[F],
    ctx: ToolCallContext,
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
    ctx: ToolCallContext
) -> Any:
    """
    执行一个名称与参数均已通过校验的调用。

    同时会更新 ToolCallContext。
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
