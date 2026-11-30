# context.py (agent.loop.context) 定义一次 Loop 开始时的配置，以及结束后留下的结果。

from dataclasses import dataclass
from typing import Self

from llm.tool import ToolCallLLM
from message import BaseMessage


_DEFAULT_MAX_STEPS = 8


@dataclass
class ReactContext:
    """ReactContext 描述一次 ReAct Loop 开始时的配置，以及结束后留下的结果"""

    history: list[BaseMessage]
    llm: ToolCallLLM
    running: bool
    max_steps: int

    # --- Result --- #
    reply_text: str

    @classmethod
    def default(cls, llm: ToolCallLLM) -> Self:
        """获取默认的 ReactContext"""
        
        return cls(
            history=[],
            llm=llm,
            running=True,
            max_steps=_DEFAULT_MAX_STEPS,
            reply_text="",
        )
