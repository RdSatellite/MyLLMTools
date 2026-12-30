# lib.py 定义 Agent 契约。

from copy import deepcopy

from typing import List, Optional, Self

from sgllm.llm.tool import ToolCallLLM
from sgllm.message import BaseMessage

from .base import BaseAgent
from .exts import (
    Once,
    get_ctx_args_hooks,
    get_invisible_hooks,
    get_limit_hooks,
    get_once_hooks,
)
from .memory import AgentMemory
from .memory_sync import MemorySync
from .tool import Tools
from .loop import ReactContext, get_cancel_hooks, react_loop
from .loop.hooks import HookManager, Hook


DEFAULT_SYSTEM = "You are a helpful assistant."
DEFAULT_MAX_STEPS = 8


# === Hooks === #

def _build_hook_manager(
    agent: BaseAgent,
    hooks: Optional[List[Hook]]
) -> HookManager:
    """组装本次 Loop 的 HookManager。"""

    manager = HookManager()
    hooks = hooks if hooks is not None else []

    # Inner Hooks
    manager.register(*MemorySync(agent.get_memory()).hooks())
    manager.register(*get_cancel_hooks())
    
    # Ext Hooks
    manager.register(*get_ctx_args_hooks())
    manager.register(*get_limit_hooks())
    manager.register(*get_invisible_hooks())

    if isinstance(agent, Once):
        manager.register(*get_once_hooks(agent))

    # User Hooks
    manager.register(*hooks)

    return manager


# === Agent === #

class Agent(BaseAgent):
    """Agent，持有 memory 和 tool set"""

    def __init__(
        self,
        memory: AgentMemory,
        llm: ToolCallLLM,
        tools: Optional[Tools] = None,
        max_steps: int = DEFAULT_MAX_STEPS,
        hooks: Optional[List[Hook]] = None,
    ) -> None:
        """
        Args:
            memory: Agent 的记忆
            llm: 本次 Agent 使用的 ToolCallLLM
            tools: Agent 的工具集；为 None 时从空开始
            max_steps: 一次 Loop 最多允许的工具 Round 数，超出时会导致放弃
            hooks: 在 Loop 扩展点上运行的 Hook
        """
        self.memory = memory
        self.llm = llm
        self.tools = tools if tools is not None else []
        self.max_steps = max_steps
        self.hook_manager = _build_hook_manager(self, hooks)

    def invoke(self, msg: BaseMessage) -> str:
        """处理 `msg`，持续执行工具 Round，直到模型不再请求调用工具。"""
        self.memory.append([msg])

        ctx = ReactContext.default(
            self.llm, 

            # 考虑到部分 tools 可能带有在 loop 中被修改的临时变量（例如，调用次数限制）
            # 使用 deepcopy 完全拷贝 tools，使得 Agent 的 tools 设置不会由于 ReactContext 直接改变
            # NOTE: 需要特别确认 tools 可以被 deepcopy；
            # NOTE: 即不可含有锁等无法 deepcopy 的成员，或者重写 __deepcopy__ 方法
            deepcopy(self.tools)    
        )
        ctx.max_steps = self.max_steps

        react_loop(
            ctx,
            self.hook_manager,
        )

        return ctx.reply_text

    # --- Memory --- #

    def get_memory(self) -> AgentMemory:
        return self.memory

    def forget_all(self) -> None:
        self.memory._work.clear()

    # --- Tool --- #

    def set_tools(self, tools: Tools) -> None:
        self.tools = tools
    
    @classmethod
    def default(cls, llm: ToolCallLLM) -> Self:
        """默认构造。"""
        return cls(
            AgentMemory.default(DEFAULT_SYSTEM),
            llm,
            [],
            DEFAULT_MAX_STEPS,
            [],
        )
