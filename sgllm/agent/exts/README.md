# Agent Extensions Usages

此文件记录 `sgllm.agent.exts` 中各扩展特性的用法

## limit (`sgllm.agent.exts.limit`)

导入 package：

```python
from sgllm.agent.exts import Limit, get_limit_hooks
```

### 1. 为 Function 实现 Limit

`Limit` 是 `Function` 的可选能力，通过继承 `(Function 实现类, Limit)` 并实现两个方法：

```python
from dataclasses import dataclass
from typing import Any

from sgllm.llm.tool.provider.openai import OpenAIFunction

from sgllm.agent.exts import Limit


@dataclass
class YourFunction(OpenAIFunction, Limit):
    """通过继承 (OpenAIFunction, Limit) 实现调用次数限制能力"""

    limit: int = 0

    # --- Impl Limit --- #

    def set_limit(self, limit: int) -> None:
        self.limit = limit

    def get_limit(self) -> int:
        return self.limit

    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        function = data["function"]
        function["description"] = (
            f"{self.description}（剩余调用次数：{self.limit}）"
        )
        return data
```

### 2. 设置剩余次数

```python
tool = YourFunction.from_callable(add, "add", {"a": "a", "b": "b"})
tool.set_limit(3)
```

`set_limit` 设置的是本次运行的剩余调用次数。

### 3. 注册 Hooks

`Agent` 内部已默认注册 `get_limit_hooks()`；直接使用 `react_loop` 时需要手动注册：

```python
hook_manager.register(*get_limit_hooks())
```

### 说明

- `BeforeExec` 检查并拒绝超出剩余次数的调用，拒绝回执写入 `round_ctx.history`；
- `AfterExec` 按本轮实际执行的调用扣减剩余次数；
- Hook 依赖 `ctx.tools` 与 `round_ctx.extra["decision"]`；
- 示例中的 `YourFunction.to_dict()` 会把剩余次数追加到 `description`，便于模型感知；不需要时可移除该覆盖。

## invisible (`sgllm.agent.exts.invisible`)

标记工具对模型不可见。

导入 package：

```python
from sgllm.agent.exts import Invisable, get_invisible_hooks
```

### 1. 为 Function 实现 Invisable

`Invisable` 是 `Function` 的可选能力，通过继承 `(Function 实现类, Invisable)` 并实现两个方法：

```python
from dataclasses import dataclass

from sgllm.llm.tool.provider.openai import OpenAIFunction

from sgllm.agent.exts import Invisable


@dataclass
class YourFunction(OpenAIFunction, Invisable):
    _visable: bool = True

    # --- Impl Invisable --- #

    def set_visable(self, visable: bool) -> None:
        self._visable = visable

    def get_visable(self) -> bool:
        return self._visable
```

`visable` 是 `get_visable()` 的糖：`tool.visable` 等价于 `tool.get_visable()`。

### 2. 隐藏工具

```python
tool.set_visable(False)
```

### 3. 注册 Hooks

`Agent` 内部已默认注册 `get_invisible_hooks()`；直接使用 `react_loop` 时需要手动注册：

```python
hook_manager.register(*get_invisible_hooks())
```

### 说明

- `BeforeDecide` 把不可见工具从本轮交给模型的工具列表中移除，`AfterDecide` 恢复完整工具集；
- 不可见的工具仍然可以按名调用（例如由其它 Hook 注入调用）；
- 隐藏只影响模型本轮看到的工具列表，不会修改 `Agent.tools` 中的工具本身。

## once (`sgllm.agent.exts.once`)

标记 Agent 只能被运行一次。

导入 package：

```python
from sgllm.agent.exts import Once, get_once_hooks
```

### 1. 声明一次性 Agent

`Once` 是能力协议；示例通过 `(Agent, Once)` 显式声明能力，并实现 `done` / `mark_as_done`：

```python
from sgllm.llm.tool import ToolCallLLM

from sgllm.agent import Agent
from sgllm.agent.exts import Once
from sgllm.agent.memory import AgentMemory


class MyOnceAgent(Agent, Once):
    def __init__(self, llm: ToolCallLLM) -> None:
        self._done: bool = False
        super().__init__(AgentMemory.default("You are a helpful assistant."), llm)

    # --- Impl Once --- #

    @property
    def done(self) -> bool:
        return self._done

    def mark_as_done(self) -> None:
        self._done = True
```

### 2. 注册 Hooks

`Agent` 内部按 `isinstance(agent, Once)` 自动注册 `get_once_hooks(agent)`；直接使用 `react_loop` 时需要手动注册：

```python
hook_manager.register(*get_once_hooks(agent))
```

### 3. 行为

- 首次运行结束后，`AfterLoop` 调用 `mark_as_done()`；
- 第二次调用在 `BeforeLoop` 被拒绝：先向 `get_memory()` 写入 `AssistantMessage` 回执，再抛 `RuntimeError`；
- `get_once_hooks` 依赖 `Once + BaseAgent`（通过 `BaseAgent.get_memory()` 访问记忆）。

### 4. 说明

- `Once` 只声明 `done` / `mark_as_done`；`get_memory` 由 `BaseAgent` 提供。
- 拒绝时用户消息已在 memory 中，拒绝回执紧随其后。
- `mark_as_done` 位于 `AfterLoop` 的 `finally` 中，失败结束的运行也会被视为已运行；若需要区分，可在 `mark_as_done` 内自行判断。
