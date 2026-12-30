# structured (`sgllm.llm.structured`)

提供结构化输出（Structured Output）相关的请求与能力。

## 契约

### StructuredReq

被标记为 StructuredReq 的请求视为需要结构化输出。

示例用法：

```python
from pydantic import BaseModel
from sgllm.llm.structured import StructuredReq

class Answer(BaseModel):
    summary: str
    score: int

req: StructuredReq[Answer] = {
    "messages": [...],
    "schema": Answer,
}
```

### StructuredLLM

接口 StructuredLLM 的 LLM Client 实现类应当在 BaseLLM 的基础上提供结构化输出能力：

```python
class StructuredLLM(BaseLLM, Protocol):
    def send_structured[T: BaseModel](
        self,
        req: StructuredReq[T],
        **kwargs
    ) -> T:
        ...
```

#### 实现 StructuredLLM

##### 方式一：供应商 SDK 直接支持的情形

若供应商 SDK 直接支持结构化输出（例如可选择 JSON / Structured Output 模式），
应当考虑采用供应商原生支持的格式予以支持。

##### 方式二：基于文本协议实现

库内置的 `Helper` 提供了基于文本协议的 Structured Output 实现支持：

- `Helper.get_json_schema(schema)` 生成格式指令；
- 调用 `send` 获得文本回复；
- `Helper.parse(raw, schema)` 解析为 Pydantic 对象。

可以参考以下代码完成 `send_structured()` 的编写：

```python
from typing import Any

from pydantic import BaseModel

from sgllm.message import SystemMessage

from sgllm.llm.base import BaseLLM, BaseReq
from sgllm.llm.structured import StructuredHelper, StructuredLLM, StructuredReq


class StructuredClient(StructuredLLM):
    def __init__(self, llm: BaseLLM):
        self.llm = llm

    def send(self, req: BaseReq, **kwargs: Any) -> str:
        return self.llm.send(req, **kwargs)

    def send_structured[T: BaseModel](
        self,
        req: StructuredReq[T],
        **kwargs: Any
    ) -> T:
        schema = req["schema"]
        messages = [
            SystemMessage(StructuredHelper.get_json_schema(schema)),
            *req["messages"],
        ]
        raw = self.llm.send({"messages": messages}, **kwargs)
        return StructuredHelper.parse(raw, schema)
```

使用方式：

```python
from sgllm.llm.provider.deepseek import DeepSeek

client = StructuredClient(DeepSeek(api_key="sk-..."))
answer = client.send_structured({
    "messages": [...],
    "schema": Answer,
})
```

基于文本协议的方法依赖于语言模型本身的指令遵循与输出稳定性，优先级应当低于供应商的原生实现。

## 注意

- 此实现中，格式指令作为首条 `SystemMessage` 注入。
- `Helper.parse` 解析失败时抛 `ValueError`，不做重试。
- 泛型 TypedDict 与 PEP 695 方法泛型需要 Python 3.12+。

## 已知问题

### 使用 uuid 作为参数时，造成频繁失败与重试

LLM 并不擅长 “抄写” 一个冗长的 uuid，您应该使用 utils.alias 为此类参数提供别名，或是使用其它方法来合理地减少发送给语言模型的参数复杂程度

### 请求体较为复杂时，造成频繁失败与重试

请求体越是复杂，您在一次回答中能够获得合法回复的概率越低。尽管构造多个 StructuredReq 将会增加您的开销，但若复杂请求体无法获得合理响应，您应该尝试拆分它，多次发送后合并结果。

对于嵌套结构，更需要尤其注意。

此现象会由于模型能力的变化，以及思考强度的改变而变化。您应该结合实际情况判断。
