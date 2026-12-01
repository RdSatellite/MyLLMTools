# context.py (agent.tool.context) 定义工具调用的运行上下文

from dataclasses import dataclass, field
from typing import Any, Self

from sgllm.message import BaseMessage


@dataclass
class ToolCallContext:
    """
    ToolCallContext 承载一次工具调用任务使用的运行上下文

    中间结果也会被保存在 ToolCallContext 中，例如，模型的回答会被写入到 history 中
    """

    history: list[BaseMessage]
    extra: dict[str, Any] = field(default_factory=dict)   # 其它属性

    @classmethod
    def default(cls) -> Self:
        """获取默认的 ToolCallContext"""
        return cls(history=[])
