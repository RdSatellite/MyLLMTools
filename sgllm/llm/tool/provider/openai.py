# openai.py (llm.tool.provider.openai) 提供 Tool 实体的 OpenAI 实现

from dataclasses import dataclass
from typing import Any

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
class OpenAIParameters(Parameters[OpenAIProperty]):
    """OpenAI 格式的 Parameters"""

    @classmethod
    def property_type(cls) -> type[OpenAIProperty]:
        return OpenAIProperty

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                name: prop.to_dict()
                for name, prop in self.properties.items()
            },
            "required": list(self.required),
        }


@dataclass
class OpenAIFunction(Function[OpenAIParameters]):
    """OpenAI 格式的 Function Tool"""

    @classmethod
    def parameters_type(cls) -> type[OpenAIParameters]:
        return OpenAIParameters

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters.to_dict(),
            },
        }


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
