# package hooks (agent.loop.hooks) 定义 Loop / Round 的扩展点与 Hook 管理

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
    RoundHook,
    RoundHookFn,
    RunHook,
    RunHookFn,
)
from .manager import EXT_POINTS, ExtPoint, HookManager
from .priority import Priority, sort_by_priority


__all__ = [
    # 扩展点
    "BeforeLoop", "BeforeRound", "BeforeDecide", "AfterDecide",
    "BeforeExec", "AfterExec", "AfterRound", "AfterLoop",

    # Hook 基类
    "Hook", "RunHook", "RoundHook",

    # Hook 签名
    "RunHookFn", "RoundHookFn",

    # HookManager
    "ExtPoint", "EXT_POINTS", "HookManager",

    # 优先级
    "Priority", "sort_by_priority",
]
