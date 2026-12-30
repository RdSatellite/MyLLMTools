# base.py (agent.base) 定义 Agent 的基础契约

from typing import Protocol, runtime_checkable

from sgllm.llm.tool import ToolCallLLM
from sgllm.message import BaseMessage

from .memory import AgentMemory
from .tool import Tools


@runtime_checkable
class BaseAgent(Protocol):
    """BaseAgent 定义 Agent 的状态与能力契约"""

    llm: ToolCallLLM
    tools: Tools
    max_steps: int

    def invoke(self, msg: BaseMessage) -> str:
        """处理 `msg`，持续执行工具 Round，直到模型不再请求调用工具"""
        ...

    def set_tools(self, tools: Tools) -> None:
        """替换 Agent 的工具集"""
        ...

    def forget_all(self) -> None:
        """清空工作记忆"""
        ...

    def get_memory(self) -> AgentMemory:
        """获取 Agent 的记忆"""
        ...
