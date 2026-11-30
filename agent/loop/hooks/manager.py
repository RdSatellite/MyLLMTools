# manager.py (loop.hooks.manager) 定义 HookManager：它按扩展点注册 Hooks，
# 此后，被注册的 Hooks 将按照顺序在循环运行期间被调用

from typing import Dict, List, Type

from ..context import ReactContext
from ...tool import ToolCallContext
from .base import (
    AfterDecide,
    AfterExec,
    AfterLoop,
    AfterRound,
    BeforeDecide,
    BeforeExec,
    BeforeLoop,
    BeforeRound,
    Hook,
)
from .priority import sort_by_priority


ExtPoint = Type[Hook]
"""一个扩展点即一个 Hook 类。"""


EXT_POINTS: tuple[ExtPoint, ...] = (
    BeforeLoop,
    BeforeRound,
    BeforeDecide,
    AfterDecide,
    BeforeExec,
    AfterExec,
    AfterRound,
    AfterLoop,
)
"""全部扩展点，按单个 Agent Loop 的触发顺序排列。"""


class HookManager:
    """HookManager 即 Hooks 的管理类，持有各扩展点上登记的 Hook"""

    def __init__(self) -> None:
        self._hooks: Dict[ExtPoint, List[Hook]] = {
            point: [] for point in EXT_POINTS
        }

    def register(self, *hooks: Hook) -> None:
        """将 `hooks` 登记到它们各自的扩展点。"""

        for hook in hooks:
            self._hooks[type(hook)].append(hook)

        # Ext：Priority
        # (point, pointed_hooks): (扩展点，扩展点上的所有 hooks)
        for point, pointed_hooks in self._hooks.items():
            self._hooks[point][:] = sort_by_priority(self._hooks[point])

    def invoke(
        self,
        point: ExtPoint,
        ctx: ReactContext,
        round_ctx: ToolCallContext | None = None,
    ) -> None:
        """
        运行在 `point` 上登记的 Hook，优先级数值小的先执行。

        优先级相同的 Hook 保持其注册时的先后顺序；Round 级扩展点会同时传入
        `round_ctx`。
        """
        for hook in self._hooks[point]:
            hook.invoke(ctx, round_ctx)
