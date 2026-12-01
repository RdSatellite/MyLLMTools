# base.py (loop.hooks.base) 定义 hook 的基类

from abc import ABC
from typing import Callable

from .priority import Priority
from ..context import ReactContext
from ...tool import ToolCallContext


type LoopHookFn = Callable[[ReactContext], None]
"""作用于一次 React Loop 的 Hook Fn"""

type RoundHookFn = Callable[[ReactContext, ToolCallContext], None]
"""作用于单个 React Round 轮次的 Hook Fn；同时可访问 LoopCtx"""


class Hook(ABC, Priority):
    """Hook 在指定的 Agent Loop 扩展点执行 Callable 对象"""

    def __init__(self, fn: Callable) -> None:
        self.fn = fn

        self._priority = 0

    def invoke(
        self,
        loop_ctx: ReactContext,
        round_ctx: ToolCallContext | None = None,
    ) -> None:
        if round_ctx is None:
            self.fn(loop_ctx)
        else:
            self.fn(loop_ctx, round_ctx)

    # --- Impl Priority --- #

    @property
    def priority(self) -> int:
        return self._priority

    def set_priority(self, priority: int) -> None:
        self._priority = priority


class LoopHook(Hook):
    """LoopHook 表示 Loop 级扩展点上的 Hook。"""

    def __init__(self, fn: LoopHookFn) -> None:
        super().__init__(fn)


class RoundHook(Hook):
    """RoundHook 表示 Round 级扩展点上的 hook。"""

    def __init__(self, fn: RoundHookFn) -> None:
        super().__init__(fn)


class BeforeLoop(LoopHook):
    """BeforeLoop Hook 将会在循环的首个 round 之前运行"""


class BeforeRound(LoopHook):
    """BeforeRound Hook 将会在任何一个 round 开始前运行"""


class AfterRound(LoopHook):
    """AfterRound Hook 将会在任何一个 round 结束后运行"""


class AfterLoop(LoopHook):
    """AfterLoop Hook 将会在循环结束后运行"""


class BeforeDecide(RoundHook):
    """BeforeDecide Hook 将会在询问模型本轮要调用什么之前运行"""


class AfterDecide(RoundHook):
    """AfterDecide Hook 将会在模型决定调用之后、实际调用执行之前运行"""


class BeforeExec(RoundHook):
    """BeforeExec Hook 将会在本轮的实际调用执行之前运行"""


class AfterExec(RoundHook):
    """AfterExec Hook 将会在本轮所有调用都结束之后运行"""
