# entity.py (tool.entity) 定义工具调用相关实体类

import json
import inspect
from dataclasses import dataclass
from typing import Any, Callable, Protocol, Self, runtime_checkable

from .util import py_type_to_json_type, tool_name_of


# 目前仅支持 Function 类型的工具调用
type Tools = list["Function[Any]"]


@runtime_checkable
class Serialize(Protocol):
    """Serialize 约定了 Tool 下各实体的转换方法"""

    def to_dict(self) -> dict[str, Any]:
        """转换为 dict 形式，以供 LLM 调用"""
        raise NotImplementedError

    def serialize(self) -> str:
        """转换为 str 形式，以供日志、持久化等使用"""
        return json.dumps(self.to_dict(), ensure_ascii=False)


# --- Tool entities (for LLM tool-call usages) --- #


@dataclass
class Property(Serialize):
    """Property 是 Function Tool 的单条参数"""

    type: str
    description: str


@dataclass
class Parameters[P: Property](Serialize):
    """Parameters 表示 Function Tool 的所有参数"""

    properties: dict[str, P]
    required: list[str]

    @classmethod
    def property_type(cls) -> type[P]:
        """所绑定的 Property 类型"""
        raise NotImplementedError


@dataclass
class Function[P: Parameters](Serialize):
    """Function 表示可被 LLM 调用的工具函数（Function Tool）"""

    name: str
    description: str
    parameters: P

    fn: Callable

    @classmethod
    def parameters_type(cls) -> type[P]:
        """所绑定的 Parameters 类型"""
        raise NotImplementedError


    def __call__(self, args: dict[str, Any]) -> Any:
        """使用 args 调用底层函数"""
        sig = inspect.signature(self.fn)
        bound = sig.bind(**args)
        bound.apply_defaults()

        return self.fn(*bound.args, **bound.kwargs)


    def content_of(self, result: Any) -> str:
        """
        把工具结果转换为 `role: "tool"` 消息所需的字符串。

        适用于所有工具的通用规则：str 原样返回（provider 所需的形态），
        其他类型序列化为 JSON 文本。若某个工具需要更复杂的处理，可重写此方法。
        """
        return result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)


    @classmethod
    def from_callable(
        cls,
        fn: Callable,
        tool_description: str,
        param_descriptions: dict[str, str],
        tool_name: str | None = None
    ) -> Self:
        """
        从可调用对象构造函数工具。

        Args:
            fn: 原始 Python 可调用对象
            tool_description: 面向 LLM 的工具描述
            param_descriptions: {参数名: 参数描述}，所有参数都必须提供描述
            tool_name: 覆盖工具名；为 None 时使用限定名并将点替换为下划线
        """
        sig = inspect.signature(fn)
        tool_name = tool_name or tool_name_of(fn)

        properties: dict[str, Any] = {}
        required: list[str] = []

        param_cls = cls.parameters_type()
        prop_cls = param_cls.property_type()

        for name, param in sig.parameters.items():
            if name not in param_descriptions:
                raise ValueError(f"Missing manual description for parameter `{name}`")

            if param.default is inspect.Parameter.empty:
                required.append(name)

            annot = param.annotation
            if annot is inspect.Parameter.empty:
                raise ValueError(f"Missing param type for parameter `{name}`")
            else:
                json_type = py_type_to_json_type(annot)

            properties[name] = prop_cls(
                type=json_type,
                description=param_descriptions[name]
            )

        param_entity = param_cls(properties=properties, required=required)
        return cls(
            name=tool_name,
            description=tool_description,
            parameters=param_entity,
            fn=fn
        )


# --- Tool-call Results --- #


@dataclass
class ToolCall(Serialize):
    """ToolCall 表示模型决定调用的一个工具，来自 provider 响应"""

    id: str
    name: str
    arguments: str
