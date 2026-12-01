# client.py 提供 DeepSeek 的 BaseLLM / StructuredOutput / ToolCall 实现

from dataclasses import dataclass
from typing import Any, Self

from openai import OpenAI
from pydantic import BaseModel

from ...base import BaseReq
from ...structured.helper import Helper
from ...structured.lib import StructuredLLM, StructuredReq
from ...tool.lib import ToolCallDecision, ToolCallLLM, ToolCallReq
from ...tool.provider.openai import OpenAIFunction, OpenAIToolCall
from sgllm.message import SystemMessage

from .enums import Model, ReasoningEffort, ThinkingType


_BASE_URL = "https://api.deepseek.com"


@dataclass
class ChatSettings:
    """DeepSeek 的默认设置项"""

    model: Model
    stream: bool

    thinking_type: ThinkingType
    reasoning_effort: ReasoningEffort

    @classmethod
    def default(cls) -> Self:
        return cls(
            model=Model.DEEPSEEK_FLASH,
            stream=False,
            reasoning_effort=ReasoningEffort.LOW,
            thinking_type=ThinkingType.DISABLED
        )


class DeepSeek(
    StructuredLLM, 
    ToolCallLLM[OpenAIFunction, OpenAIToolCall]
):
    """DeepSeek 的 LLM 实现"""

    @classmethod
    def tool_type(cls) -> type[OpenAIFunction]:
        """所处理的 Tool 类型"""
        return OpenAIFunction

    @classmethod
    def call_type(cls) -> type[OpenAIToolCall]:
        """返回的 ToolCall 类型"""
        return OpenAIToolCall

    def __init__(self, api_key: str):
        self.client = OpenAI(
            api_key = api_key,
            base_url = _BASE_URL
        )
        self.settings = ChatSettings.default()

    def _get_params(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        params: dict[str, Any] = {
            "model": self.settings.model,
            "stream": self.settings.stream,
            "reasoning_effort": self.settings.reasoning_effort,
            "thinking_type": self.settings.thinking_type
        }
        params.update(kwargs)

        if params["stream"]:
            raise NotImplementedError(
                "Streaming is not supported yet."
            )

        # 在 openai 中，thinking_type 被表示为 extra_body 中的部分
        thinking_type = params.pop("thinking_type")
        extra_body = dict(params.get("extra_body") or {})
        extra_body["thinking"] = {"type": str(thinking_type)}
        params["extra_body"] = extra_body

        return params

    # --- Impl BaseLLM --- #

    def send(self, req: BaseReq, **kwargs: Any) -> str:
        params = self._get_params(kwargs)
        params["messages"] = [m.to_dict() for m in req["messages"]]

        response = self.client.chat.completions.create(**params)

        return response.choices[0].message.content or ""

    # --- Impl StructuredOutput --- #

    def send_structured[T: BaseModel](
        self,
        req: StructuredReq[T],
        **kwargs: Any
    ) -> T:
        schema = req["schema"]
        messages = [
            SystemMessage(Helper.get_json_schema(schema)),
            *req["messages"]
        ]

        raw = self.send({"messages": messages}, **kwargs)

        return Helper.parse(raw, schema)

    # --- Impl ToolCallLLM --- #

    def decide_callings(
        self,
        req: ToolCallReq[OpenAIFunction],
        **kwargs: Any
    ) -> ToolCallDecision[OpenAIToolCall]:
        params = self._get_params({**kwargs, "stream": False})
        params["messages"] = [m.to_dict() for m in req["messages"]]
        params["tools"] = [tool.to_dict() for tool in req["tools"]]

        response = self.client.chat.completions.create(**params)
        choice = response.choices[0]
        message = choice.message

        calls: list[OpenAIToolCall] = []
        for call in message.tool_calls or []:
            if call.type != "function":
                raise ValueError(f"Unsupported tool call type {call.type!r}")
            calls.append(OpenAIToolCall(
                id=call.id,
                name=call.function.name,
                arguments=call.function.arguments,
            ))

        return ToolCallDecision(
            content=message.content or "",
            finish_reason=choice.finish_reason,
            calls=calls,
        )
