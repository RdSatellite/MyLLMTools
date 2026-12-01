# work.py 定义工作记忆块，即与 Agent 的实时交互消息

import math

from typing import List, Optional, Self

from ..base import MemoryBlock
from sgllm.message import BaseMessage, MessageTrimmer
from sgllm.message.trimmer import DEFAULT_CAP_TOKENS


class WorkMemoryBlock(MemoryBlock):
    """工作记忆，若所持 messages 超出容量，从最旧的一端开始裁剪。"""

    def __init__(
        self,
        messages: Optional[List[BaseMessage]] = None,
        trimmer: Optional[MessageTrimmer] = None
    ) -> None:
        """
        Args:
            messages: 所持消息；为 None 时从空开始。
            trimmer: 消息裁剪器；为 None 时禁用。
        """
        self._messages: List[BaseMessage] = messages if messages is not None else []
        self._trimmer = trimmer
        self._trim()

    # --- Impl MemoryBlock --- #

    def get_messages(self) -> List[BaseMessage]:
        """当前持有的消息，最旧的在前。"""
        return self._messages

    # --- Data Management --- #

    def append(self, messages: List[BaseMessage]) -> None:
        """追加 messages，会在超出容量时执行裁剪"""
        self._messages.extend(messages)
        self._trim()

    def adopt(self, messages: List[BaseMessage]) -> None:
        """使用新的 messages 替换掉所持内容"""
        self._messages[:] = messages
        self._trim()

    def clear(self) -> None:
        """重置此记忆块。"""
        self._messages.clear()

    def set_trimmer(self, trimmer: Optional[MessageTrimmer]) -> None:
        """设置 MessageTrimmer，为 None 时表示禁用"""
        self._trimmer = trimmer
        self._trim()

    def _trim(self) -> None:
        """令 MessageTrimmer 裁剪所持 messages"""
        if self._trimmer is not None:
            self._messages[:] = self._trimmer.trim(self._messages)

    # --- Presets --- #

    @classmethod
    def default(cls) -> Self:
        """
        以默认设置获得 WorkMemoryBlock

        Trimmer 设置为不限上下文数，1M context
        """

        return cls(
            None,
            MessageTrimmer(cap_turns=math.inf, cap_tokens=DEFAULT_CAP_TOKENS)
        )
