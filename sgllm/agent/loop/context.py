# context.py (agent.loop.context) 定义一次 Loop 开始时的配置，以及结束后留下的结果。

from dataclasses import dataclass, field
from typing import Any, Self

from sgllm.llm.tool import ToolCallLLM
from sgllm.message import BaseMessage

from ..tool import Tools


_DEFAULT_MAX_STEPS = 8


@dataclass
class ReactContext:
    """ReactContext 描述一次 ReAct Loop 开始时的配置，以及结束后留下的结果"""

    history: list[BaseMessage]
    llm: ToolCallLLM
    tools: Tools
    running: bool
    max_steps: int

    # --- Result --- #
    reply_text: str

    # --- Extras --- #
    extra: dict[str, Any] = field(default_factory=dict)   # 其它属性

    @classmethod
    def default(cls, llm: ToolCallLLM, tools: Tools) -> Self:
        """获取默认的 ReactContext"""

        return cls(
            history=[],
            llm=llm,
            tools=tools,
            running=True,
            max_steps=_DEFAULT_MAX_STEPS,
            reply_text="",
        )
