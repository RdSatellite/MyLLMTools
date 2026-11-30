# react.py (agent.loop.react) 定义 ReAct Agent 循环

from typing import Dict, Union

from llm.tool import ToolCallLLM
from message import MessagesBuilder
from ..tool import (
    Function,
    Tools,
    ToolCallContext,
    ToolCallDecision,
    UnknownToolError,
    decide_callings,
    execute,
    index_tools,
    resolve_tool,
)

from .context import ReactContext
from .hooks import (
    AfterDecide,
    AfterExec,
    AfterLoop,
    AfterRound,
    BeforeDecide,
    BeforeExec,
    BeforeLoop,
    BeforeRound,
    ExtPoint,
    HookManager,
)


def _trigger_hook(
    hook_manager: HookManager,
    ctx: Union[ReactContext, ToolCallContext],
    point: ExtPoint,
) -> None:
    """触发在扩展点上登记的 Hook"""
    hook_manager.invoke(point, ctx)


def react_loop(
    tools: Tools,
    ctx: ReactContext,
    hook_manager: HookManager,
) -> ReactContext:
    """
    React Loop 实现。

    持续运行 `ctx.history`，直到模型不再请求调用工具。一次调用描述为一个 Loop，
    每轮 `_decide` -> `_exec` 则被描述为一个 Round；每个 Round 结束后，
    Round 中的上下文会被并入 `ctx.history`。

    模型调用通过 `ctx.llm`（`ToolCallLLM`）发起。

    Args:
        tools: 本次 Loop 可用的工具。
        ctx: Loop 上下文，携带 LLM 与 history，并被原地更新。
        hook_manager: 管理各扩展点上 Hook 的调用。

    Returns:
        ReactContext: 传入的上下文，原地更新；最终回答位于 `ctx.reply_text`。

    Raises:
        RuntimeError: 模型在最大步数耗尽后仍然请求调用工具。
    """

    # 验证 tools 参数合法性
    by_name = index_tools(tools)

    _trigger_hook(hook_manager, ctx, BeforeLoop)

    try:
        for _ in range(ctx.max_steps):

            _trigger_hook(hook_manager, ctx, BeforeRound)

            # 某个 Loop 级 Hook 在开始前终止了 Loop
            if not ctx.running:
                return ctx

            # 每个 Round 均会持有一个临时的 round_ctx，在本轮结束后写回 `ctx`
            round_ctx = ToolCallContext(history=list(ctx.history))

            decision = _decide(ctx.llm, tools, round_ctx, hook_manager)

            # 纯文本回答结束本次 Loop，并将该 Round 并入 `ctx.history`
            if not decision.calls:
                ctx.reply_text = decision.content
                ctx.running = False
                ctx.history[:] = round_ctx.history
                _trigger_hook(hook_manager, ctx, AfterRound)
                return ctx

            _exec(by_name, round_ctx, decision, hook_manager)

            # Round 结束，round_ctx 的信息同步回 `ctx`
            ctx.history[:] = round_ctx.history

            _trigger_hook(hook_manager, ctx, AfterRound)

            # 某个 Loop 级 Hook 在轮次结束后终止了本次 Loop
            if not ctx.running:
                return ctx

        raise RuntimeError(
            f"react loop was still asking for tools after {ctx.max_steps} steps"
        )
    finally:
        _trigger_hook(hook_manager, ctx, AfterLoop)


def _decide(
    llm: ToolCallLLM,
    tools: Tools,
    round_ctx: ToolCallContext,
    hook_manager: HookManager,
) -> ToolCallDecision:
    """询问模型本轮要调用什么。"""

    _trigger_hook(hook_manager, round_ctx, BeforeDecide)

    # decide_callings 会把本轮的 assistant 消息（ai_calls / ai）写入 round_ctx.history
    decision = decide_callings(llm, tools, round_ctx)

    _trigger_hook(hook_manager, round_ctx, AfterDecide)

    return decision


def _exec(
    by_name: Dict[str, Function],
    round_ctx: ToolCallContext,
    decision: ToolCallDecision,
    hook_manager: HookManager,
) -> None:
    """执行本轮的所有调用，每个调用各写一条回执。"""

    _trigger_hook(hook_manager, round_ctx, BeforeExec)

    # 每个调用一条回执，顺序与模型请求的先后一致
    for call in decision.calls:
        try:
            tool = resolve_tool(call, by_name)
        except UnknownToolError as exc:
            # 没有可执行的工具，因此这是循环写入的唯一一条回执
            round_ctx.history[:] = MessagesBuilder.from_messages(
                round_ctx.history
            ).tool(call.id, f"Error: {exc}").build()
            continue

        execute(tool, call, round_ctx)

    _trigger_hook(hook_manager, round_ctx, AfterExec)
