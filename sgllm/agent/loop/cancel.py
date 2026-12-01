# cancel.py (agent.loop.cancel) 提供终止 Loop 运行的功能支持

from typing import Any

from .context import ReactContext
from .hooks.base import Hook, BeforeRound, BeforeDecide, BeforeExec


# 确保在最后执行
_CANCEL_PRIORITY = 4


class Cancelled(BaseException):
    """任务被中止"""


def cancel_if_not_running(ctx: ReactContext, *_: Any) -> None:
    """检查 running 标记，若为 False 则立即终止"""
    if not ctx.running:
        raise Cancelled

    
def get_cancel_hooks() -> list[Hook]:
    """获得运行判定 Hooks"""

    hooks: list[Hook] = [
        BeforeRound(cancel_if_not_running),
        BeforeDecide(cancel_if_not_running),
        BeforeExec(cancel_if_not_running),
    ]

    for hook in hooks:
        hook.set_priority(_CANCEL_PRIORITY)

    return hooks
