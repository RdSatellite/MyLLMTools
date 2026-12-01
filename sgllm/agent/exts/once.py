# once.py 标记此 Agent 只能运行一次

from typing import Protocol, runtime_checkable

from sgllm.message import AssistantMessage

from ..base import BaseAgent
from ..loop import ReactContext
from ..loop.hooks import Hook, BeforeLoop, AfterLoop


_REJECT_MESSAGE = "this agent can only run once, and it has already run."


@runtime_checkable
class Once(Protocol):
    """Once 声明此 agent 只能运行一次"""

    @property
    def done(self) -> bool:
        """是否已经被运行过"""
        ...

    def mark_as_done(self) -> None:
        """标记此 Agent 已经被运行过"""
        ...


class OnceAgent(Once, BaseAgent, Protocol):
    """同时满足 Once 与 BaseAgent 的 Agent"""


def get_once_hooks(agent: OnceAgent) -> list[Hook]:
    """获得 Protocol Once 需要注册的 Hooks"""

    def reject_second_run(ctx: ReactContext) -> None:
        if agent.done:
            agent.get_memory().append([AssistantMessage(_REJECT_MESSAGE)])
            raise RuntimeError(_REJECT_MESSAGE)

    def mark_as_done(ctx: ReactContext) -> None:
        agent.mark_as_done()

    hooks: list[Hook] = [
        BeforeLoop(reject_second_run),
        AfterLoop(mark_as_done),
    ]
    return hooks
