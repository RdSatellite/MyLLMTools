# lib.py (llm.tool.lib) 包含有关工具调用的定义和能力契约

import json

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from ..base import BaseLLM, BaseReq

from .entity import Function, ToolCall
from .error import ToolParamError
from .util import json_type_matches


# F 即工具类型 (Tool Type)，等价于目前仅支持的 Function 类型
class ToolCallReq[F: Function](BaseReq):
    """ToolCallReq 表示此请求为一次工具调用请求"""

    tools: list[F]


@dataclass
class ToolCallDecision[C: ToolCall]:
    """ToolCallDecision 表示模型在一轮中做出的决定"""

    content: str
    finish_reason: str
    calls: list[C]

    @classmethod
    def empty(cls) -> "ToolCallDecision[C]":
        """返回一个空的调用决定"""
        return cls(
            content = "Empty call, probably stopped by system.",
            finish_reason = "",
            calls = []
        )


@runtime_checkable
class ToolCallLLM[F: Function, C: ToolCall](BaseLLM, Protocol):
    """ToolCallLLM 表示 LLM Client 能够处理 Tool Call"""

    # 具备 ToolCall 能力的 LLM Client，应当同时指出 Tool 的序列化方法与 ToolCall 解析方法
    # 其实现类应当继承 Function 与 ToolCall 并实现其签名中所要求的方法

    @classmethod
    def tool_type(cls) -> type[F]:
        """所处理的 Tool 类型"""
        ...

    @classmethod
    def call_type(cls) -> type[C]:
        """返回的 ToolCall 类型"""
        ...

    def decide_callings(
        self,
        req: ToolCallReq[F],
        **kwargs: Any
    ) -> ToolCallDecision[C]:
        """
        发起一次工具调用推理，询问模型本轮意图调用哪些工具。

        Args:
            req: 工具调用请求，携带对话消息（messages）与可用工具列表（tools）。
            **kwargs: 本次调用的其它设置项 (temperature 等)。

        Returns:
            ToolCallDecision: 模型本轮的决定，包含文本内容、结束原因与拟调用的工具列表。
        """
        ...


def deserialize_params(call: ToolCall, tool: Function) -> dict[str, Any]:
    """将工具调用的原始 JSON 参数转换为经过校验的 Python 参数。"""

    try:
        raw = json.loads(call.arguments)    # 实际上这里已基本完成转换。
    except json.JSONDecodeError as exc:
        raise ToolParamError(call, f"arguments are not valid JSON: {exc}") from exc

    # 防止返回 "[]" 形式的 JSON（正常应为 "{}"）。
    if not isinstance(raw, dict):
        raise ToolParamError(
            call, f"arguments must be a JSON object, got {type(raw).__name__}"
        )

    schema = tool.parameters.properties

    unknown = sorted(set(raw) - set(schema))
    if unknown:
        raise ToolParamError(call, f"unknown parameter(s) {unknown}")

    missing = sorted(set(tool.parameters.required) - set(raw))
    if missing:
        raise ToolParamError(call, f"missing required parameter(s) {missing}")

    for name, value in raw.items():
        expected = schema[name].type
        if not json_type_matches(expected, value):
            raise ToolParamError(
                call,
                f"parameter {name!r} expects {expected}, "
                f"got {type(value).__name__}: {value!r}",
            )

    return raw
