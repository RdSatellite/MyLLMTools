# limit.py (agent.exts.limit) 定义工具调用次数限制的能力协议

from typing import Any, Protocol, runtime_checkable

from sgllm.message import MessagesBuilder

from ..loop import ReactContext
from ..loop.hooks import AfterExec, BeforeExec, Hook
from ..tool import ToolCallContext


@runtime_checkable
class Limit(Protocol):
    """Limit 标记单个工具调用次数有限"""

    def set_limit(self, limit: int) -> None:
        """设置此工具的剩余调用次数"""
        ...

    def get_limit(self) -> int:
        """获得此工具的剩余调用次数"""
        ...


def get_limit_hooks() -> list[Hook]:
    """获得 Limit 需要注册的 Hooks"""

    def limited_by_name(ctx: ReactContext) -> dict[str, Any]:
        by_name: dict[str, Any] = {}
        for tool in ctx.tools:
            name = tool.name
            if isinstance(tool, Limit):
                by_name[name] = tool
        return by_name

    def refuse(ctx: ReactContext, round_ctx: ToolCallContext) -> None:
        """拒绝超出剩余次数的调用，并写回拒绝回执"""

        decision = round_ctx.extra.get("decision")
        if decision is None:
            return

        by_name = limited_by_name(ctx)
        budget: dict[str, int] = {}

        for call in list(decision.calls):
            tool = by_name.get(call.name)
            if tool is None:
                continue

            if call.name not in budget:
                budget[call.name] = tool.get_limit()

            if budget[call.name] <= 0:
                round_ctx.history[:] = (
                    MessagesBuilder.from_messages(round_ctx.history)
                    .tool(
                        call.id,
                        f"Error: tool {call.name!r} reached its call limit",
                    )
                    .build()
                )
                decision.calls.remove(call)
                continue

            budget[call.name] -= 1

    def consume(ctx: ReactContext, round_ctx: ToolCallContext) -> None:
        """按本轮实际执行的调用扣减剩余次数"""

        decision = round_ctx.extra.get("decision")
        if decision is None:
            return

        by_name = limited_by_name(ctx)

        for call in decision.calls:
            tool = by_name.get(call.name)
            if tool is None:
                continue

            tool.set_limit(tool.get_limit() - 1)

    hooks: list[Hook] = [
        BeforeExec(refuse),
        AfterExec(consume),
    ]
    return hooks
