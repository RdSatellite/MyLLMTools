# lib.py (structured.lib) 定义结构化输出的请求与能力契约

from typing import Any, Protocol, TypedDict, runtime_checkable

from pydantic import BaseModel

from sgllm.message import SystemMessage

from ..base import BaseLLM, BaseReq
from .helper import Helper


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
