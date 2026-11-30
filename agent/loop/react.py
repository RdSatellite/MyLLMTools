# react.py (agent.loop.react) 定义 ReAct Agent 循环

from typing import Dict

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

from .cancel import Cancelled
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
    ctx: ReactContext,
    point: ExtPoint,
    round_ctx: ToolCallContext | None = None,
) -> None:
    """触发在扩展点上登记的 Hook"""
    hook_manager.invoke(point, ctx, round_ctx)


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

    # --- Loop Start --- #

    _trigger_hook(hook_manager, ctx, BeforeLoop)
        
    try:
        try:
            for _ in range(ctx.max_steps):

                # --- Round Start --- #

                _trigger_hook(hook_manager, ctx, BeforeRound)

                # R1. 每个 Round 均会持有一个临时的 round_ctx，在本轮结束后写回 `ctx`
                round_ctx = ToolCallContext(history=list(ctx.history))

                try:
                    decision = _decide(ctx, tools, round_ctx, hook_manager)

                    # R2. 无工具调用，正常结束
                    if not decision.calls:
                        ctx.reply_text = decision.content
                        return ctx

                    _exec(ctx, by_name, round_ctx, decision, hook_manager)

                finally:
                    # R3. 无论 Round 正常结束还是抛出异常，都把已经写入的 ctx 结果写回
                    ctx.history[:] = round_ctx.history

                    # R4. 触发 AfterRound
                    _trigger_hook(hook_manager, ctx, AfterRound)

                # --- Round End --- #

            raise RuntimeError(
                f"react loop was still asking for tools after {ctx.max_steps} steps"
            )
        except Cancelled:
            return ctx
    finally:
        _trigger_hook(hook_manager, ctx, AfterLoop)

    # --- Loop End --- #


def _decide(
    ctx: ReactContext,
    tools: Tools,
    round_ctx: ToolCallContext,
    hook_manager: HookManager,
) -> ToolCallDecision:
    """询问模型本轮要调用什么。"""

    _trigger_hook(hook_manager, ctx, BeforeDecide, round_ctx)

    # decide_callings 会把本轮的 assistant 消息（ai_calls / ai）写入 round_ctx.history
    decision = decide_callings(ctx.llm, tools, round_ctx)

    _trigger_hook(hook_manager, ctx, AfterDecide, round_ctx)

    return decision


def _exec(
    ctx: ReactContext,
    by_name: Dict[str, Function],
    round_ctx: ToolCallContext,
    decision: ToolCallDecision,
    hook_manager: HookManager,
) -> None:
    """执行本轮的所有调用，每个调用各写一条回执。"""

    _trigger_hook(hook_manager, ctx, BeforeExec, round_ctx)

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

    _trigger_hook(hook_manager, ctx, AfterExec, round_ctx)
