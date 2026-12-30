# lib.py (structured.lib) 定义结构化输出的请求与能力契约

from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel

from ..base import BaseLLM, BaseReq


class StructuredReq[T: BaseModel](BaseReq):
    """StructuredReq 表示此请求需要结构化输出"""

    schema: type[T]


@runtime_checkable
class StructuredLLM(BaseLLM, Protocol):
    """StructuredOutput 表示 LLM Client 能够处理结构化输出"""

    def send_structured[T: BaseModel](
        self,
        req: StructuredReq[T],
        **kwargs: Any
    ) -> T:
        ...


def send_structured[T: BaseModel](
    llm: StructuredLLM,
    req: StructuredReq[T],
    retry: int = 2,
    **kwargs: Any,
) -> T:
    """
    以指定网络设置发起结构化输出请求

    库内置方法，仅用于简易场景
    
    Args:
        llm: 支持结构化输出的 llm client
        req: 请求
        retry: 重试次数
        **kwargs: 额外参数
    """

    errors: list[str] = []
    last: Exception | None = None

    for i in range(retry + 1):
        try:
            return llm.send_structured(req, **kwargs)
        except Exception as e:
            last = e
            errors.append(f"[attempt {i+1}/{retry+1}] {e!r}")

    raise ValueError(
        f"send_structured failed after {retry + 1} attempt(s):\n"
        + "\n".join(errors)
    ) from last
