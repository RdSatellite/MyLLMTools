# base.py (llm.base) 定义 LLM 的基础行为

from typing import Any, Protocol, TypedDict, runtime_checkable

from sgllm.message import BaseMessage


class BaseReq(TypedDict):
    """BaseReq 是 LLM Call 的基础请求"""

    messages: list[BaseMessage]     # 请求所携带的消息列表


@runtime_checkable
class BaseLLM(Protocol):
    """BaseLLM 是基础 LLM Client 定义"""

    def send(self, req: BaseReq, **kwargs: Any) -> str:
        """
        发起一次 LLM 推理调用，并获得回复

        Args:
            req: 此次调用使用的请求
            **kwargs: 设置项

        Returns:
            str, 推理所得结果
        """
        ...
