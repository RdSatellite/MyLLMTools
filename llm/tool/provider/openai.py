# openai.py (llm.tool.provider.openai) 提供 Tool 实体的 OpenAI 实现

from dataclasses import dataclass
from typing import Any, Callable, Self

from ..entity import Function, Parameters, Property, ToolCall


@dataclass
class OpenAIProperty(Property):
    """OpenAI 格式的 Property"""

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "description": self.description,
        }


@dataclass
class OpenAIParameters(Parameters):
    """OpenAI 格式的 Parameters"""

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                name: OpenAIProperty(prop.type, prop.description).to_dict()
                for name, prop in self.properties.items()
            },
            "required": list(self.required),
        }


@dataclass
class OpenAIFunction(Function):
    """OpenAI 格式的 Function Tool"""

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": OpenAIParameters(
                    properties=self.parameters.properties,
                    required=self.parameters.required,
                ).to_dict(),
            },
        }

    @classmethod
    def from_callable(
        cls,
        fn: Callable,
        tool_description: str,
        param_descriptions: dict[str, str],
        tool_name: str | None = None
    ) -> Self:
        tool = super().from_callable(
            fn, tool_description, param_descriptions, tool_name
        )
        tool.parameters = OpenAIParameters(
            properties=tool.parameters.properties,
            required=tool.parameters.required,
        )
        return tool


@dataclass
class OpenAIToolCall(ToolCall):
    """OpenAI 格式的 ToolCall"""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": self.arguments,
            },
        }
