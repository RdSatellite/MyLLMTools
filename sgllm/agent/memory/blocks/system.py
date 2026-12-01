# system.py 定义持有 System Prompt 等固定信息的 MemoryBlock

from typing import List, Self

from ..base import MemoryBlock
from sgllm.message import BaseMessage, MessagesBuilder


class SystemMemoryBlock(MemoryBlock):
    """System Prompt"""

    def __init__(self, messages: List[BaseMessage]) -> None:
        self._messages = messages

    # --- Impl MemoryBlock --- #

    def get_messages(self) -> List[BaseMessage]:
        return self._messages

    @classmethod
    def from_str(cls, system_prompt: str) -> Self:
        system_messages = MessagesBuilder.from_empty().system(system_prompt).build()

        return cls(system_messages)
