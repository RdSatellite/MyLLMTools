# lib.py 定义默认的 Agent 记忆实现

from typing import List, Optional, Self

from .base import BaseMemory, MemoryBlock
from .blocks import SystemMemoryBlock, WorkMemoryBlock

from sgllm.message import BaseMessage


class AgentMemory(BaseMemory):
    """Agent 的基础记忆，由 System 块、工作记忆块和其它块按顺序排列成"""

    def __init__(
        self,
        system_block: SystemMemoryBlock,
        work_block: WorkMemoryBlock,
        context_blocks: Optional[List[MemoryBlock]] = None,
    ) -> None:
        """
        Args:
            system_block: 承载 SystemPrompt 等固定设置的 MemoryBlock
            work_block: 承载工作记忆的记忆块
            context_blocks: 额外携带的记忆块
        """

        self._system = system_block
        self._work = work_block

        # 考虑到 context_blocks 不对形成稳定前缀提供任何保证，出于维持缓存命中率起见，
        # context_blocks 被排列在整个 AgentMemory 的最后
        self._context = list(context_blocks) if context_blocks is not None else []

    @property
    def system(self) -> MemoryBlock:
        return self._system

    @property
    def work(self) -> MemoryBlock:
        return self._work

    # --- Impl BaseMemory --- #

    @property
    def blocks(self) -> List[MemoryBlock]:
        return [self._system, self._work, *self._context]

    # --- Data Management --- #

    def append(self, messages: List[BaseMessage]) -> None:
        """向 WorkMemoryBlock 追加 messages"""
        self._work.append(messages)

    def adopt(self, messages: List[BaseMessage]) -> None:
        """整体替换 WorkMemoryBlock 中承载的 messages"""
        self._work.adopt(messages)

    # --- Runtime View --- #

    def render(self) -> List[BaseMessage]:
        """渲染得到在 Loop 中展示给模型的消息"""
        return [
            *self._system.get_messages(),
            *self._work.get_messages(),
            *[
                message
                for block in self._context
                for message in block.get_messages()
            ],
        ]

    # --- Presets --- #

    @classmethod
    def default(
        cls,
        system_prompt: str,
        context_blocks: Optional[List[MemoryBlock]] = None,
    ) -> Self:
        return cls(
            SystemMemoryBlock.from_str(system_prompt),
            WorkMemoryBlock.default(),
            context_blocks,
        )
