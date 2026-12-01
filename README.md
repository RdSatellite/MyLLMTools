# MyLLMTools

个人 LLM 工具库，以本地 Python 包 `sgllm` 提供。

## 模块

| 包 | 作用 |
| --- | --- |
| `sgllm.llm` | LLM 通信：`BaseLLM` / `StructuredLLM` / `ToolCallLLM` 契约与 DeepSeek provider |
| `sgllm.message` | 消息模型、`MessagesBuilder`、`MessageTrimmer` |
| `sgllm.agent` | ReAct Agent：Loop、Hook、工具编排、memory、Once / Limit 扩展 |
| `sgllm.embed` | 嵌入：DashScope / OpenAI 实现 |
| `sgllm.store` | 存储契约与 LanceDB / Milvus provider |

## 本地安装

要求 Python 3.12+。

```bash
git clone <repo-url> MyLLMTools
cd MyLLMTools

python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
# source .venv/bin/activate

pip install -e .
```

安装开发依赖（含 pytest）：

```bash
pip install -e ".[dev]"
```

运行测试：

```bash
python -m pytest
```

## 示例代码

以下示例均从本地包 `sgllm` 导入。

### 1. 普通对话

```python
from sgllm.llm.provider.deepseek import DeepSeek
from sgllm.message import UserMessage

llm = DeepSeek(api_key="sk-...")

reply = llm.send({
    "messages": [UserMessage("Hello, DeepSeek!")]
})
print(reply)
```

### 2. 结构化输出

```python
from pydantic import BaseModel

from sgllm.llm.provider.deepseek import DeepSeek
from sgllm.message import UserMessage


class Answer(BaseModel):
    summary: str
    score: int


llm = DeepSeek(api_key="sk-...")

answer = llm.send_structured({
    "messages": [UserMessage("Summarize 'hello world' with a score of 5.")],
    "schema": Answer,
})
print(answer)
```

### 3. 工具调用

```python
from sgllm.agent.tool import make_tool
from sgllm.llm.provider.deepseek import DeepSeek
from sgllm.message import UserMessage


def add(a: int, b: int) -> int:
    return a + b


llm = DeepSeek(api_key="sk-...")
tool = make_tool(llm, add, "add", {"a": "first", "b": "second"}, name="add")

decision = llm.decide_callings({
    "messages": [UserMessage("Use the add tool to compute 2 + 3.")],
    "tools": [tool],
})

for call in decision.calls:
    print(call.name, call.arguments)
```

### 4. ReAct Agent

```python
from sgllm.agent import Agent
from sgllm.agent.tool import make_tool
from sgllm.llm.provider.deepseek import DeepSeek


def add(a: int, b: int) -> int:
    return a + b


llm = DeepSeek(api_key="sk-...")
agent = Agent.default(llm)
agent.set_tools([
    make_tool(llm, add, "add", {"a": "first", "b": "second"}, name="add")
])

print(agent.invoke("What is 2 + 3? Use the tool."))
```

### 5. Embedding

```python
from sgllm.embed.dashscope import DashScopeEmbeddingFunction

embed = DashScopeEmbeddingFunction.default(
    api_key="sk-...",
    base_url="https://...",
)

vector = embed("hello")
vectors = embed(["hello", "world"])

print(len(vector), len(vectors))
```

### 6. 存储

```python
from pathlib import Path

from sgllm.store.provider.lancedb import LanceDBStore

store = LanceDBStore.default(Path("./data"))
```

## 注意

- 上述 `api_key` / `base_url` 请通过环境变量或本地 `.env` 管理，不要提交真实密钥。
- 库本身不自动加载 `.env`，需要在进程环境中提供对应变量。
