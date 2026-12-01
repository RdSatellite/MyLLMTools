# memory_sync.py 定义在一次 Agent Loop 运行时的记忆同步机制

from typing import List

from .loop import ReactContext
from .loop.hooks import (
    BeforeDecide,
    AfterDecide,
    BeforeExec,
    AfterExec,
    BeforeRound,
    Hook,
)
from .memory import AgentMemory
from .tool import ToolCallContext


class MemorySync:

    def __init__(self, memory: AgentMemory):
        self.memory = memory
        self.cursor = 0

    def init_ctx(self, ctx: ReactContext) -> None:
        """
        以所持 AgentMemory 设置 ReactContext 中的 History。

        同时会设置 memory sync cursor
        
        Args:
            ctx: 等待被同步的 context对象
        """
        
        ctx.history[:] = self.memory.render()
        self.cursor = len(ctx.history)

    def reset_cursor(self, ctx: ReactContext, round_ctx: ToolCallContext) -> None:
        """
        将 cursor 移动到本轮 history 的末尾

        在 cursor 之后追加的消息会作为新消息被并入工作记忆。
        """

        self.cursor = len(round_ctx.history)

    def sync(self, ctx: ReactContext, round_ctx: ToolCallContext) -> None:
        """
        以本轮结束后的 round_ctx 同步所持 AgentMemory

        在 `agent.loop` 中每次 `_decide` 与 `_exec` 之后触发。
        期间产生的所有消息都会被当作工作记忆。
        """

        new_messages = round_ctx.history[self.cursor:]
        if new_messages:
            self.memory.append(new_messages)
            self.cursor = len(round_ctx.history)

    def hooks(self) -> List[Hook]:
        """
        使一次 Loop 与当前记忆保持同步的 Hook 集合。

        默认 Hook 的优先级为 0，因此 Loop 的前置 Hook 使用更低的优先级、
        后置 Hook 使用更高的优先级：记忆会在其它 Hook 改动 history 之前
        完成渲染并锚定游标，而 Round 写入的内容会在其它 Hook 执行之后才被并入。
        """

        def at(hook: Hook, priority: int) -> Hook:
            hook.set_priority(priority)
            return hook

        return [
            at(BeforeRound(self.init_ctx), -1),
            at(BeforeDecide(self.reset_cursor), -1),
            at(AfterDecide(self.sync), 1),
            at(BeforeExec(self.reset_cursor), -1),
            at(AfterExec(self.sync), 1),
        ]
