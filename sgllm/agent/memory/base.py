# base.py 定义基础的 MemoryBlock 与 BaseMemory。

from abc import ABC, abstractmethod
from typing import List

from sgllm.message import BaseMessage


class MemoryBlock(ABC):
    """MemoryBlock 是 Agent 的基础记忆单元，等价于 list[BaseMessage]"""

    @abstractmethod
    def get_messages(self) -> List[BaseMessage]:
        """获得此 MemoryBlock 携带的 messages"""
        ...


class BaseMemory(ABC):
    """Agent 的标准记忆，即有序排列的 MemoryBlock"""

    @property
    @abstractmethod
    def blocks(self) -> List[MemoryBlock]:
        """获得 Memory 中承载的全部 MemoryBlocks"""
        ...

    def get_messages(self) -> List[BaseMessage]:
        """获得 Memory 中所有 MemoryBlocks 存储的 messages，按照 blocks 顺序排列"""
        return [
            message
            for block in self.blocks
            for message in block.get_messages()
        ]
