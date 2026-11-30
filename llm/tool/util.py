# util.py (llm.tool.util) 提供若干工具函数

import json
import hashlib

from typing import TYPE_CHECKING, Any, Callable, get_origin

if TYPE_CHECKING:
    from .entity import Function, ToolCall


# --- Type Translate --- #


_py2json = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}

_json2py = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "array": (list,),
    "object": (dict,),
}


def py_type_to_json_type(t: Any) -> str:
    """将 Python 类型转换为 JSON Schema 所需的 JSON 类型"""
    if t in _py2json:
        return _py2json[t]
    elif get_origin(t) in _py2json:
        return _py2json[get_origin(t)]
    else:
        raise ValueError(f"Unsupported type {t!r} when translating python type to json type.")


def json_type_matches(json_type: str, value: Any) -> bool:
    """判断运行时值是否符合给定的 JSON 类型"""
    if not isinstance(value, _json2py[json_type]):
        return False
    if json_type in ("integer", "number") and isinstance(value, bool):
        return False
    return True


# --- Name Convert --- #


def tool_name_of(fn: Callable) -> str:
    """
    限定名，将`.`替换为`_`（部分 provider 会拒绝 `.`）。
    """

    # 对于较长的 tool_name，应当使用 hashed_tool_name_of
    return f"{fn.__module__}.{fn.__qualname__}".replace(".", "_")


_HASH_HEX_LEN = 29

def hashed_tool_name_of(fn: Callable) -> str:
    """
    使用限定名的 SHA-256 摘要生成定长工具名。

    Args:
        fn (Callable): 原始 Python 可调用对象
    
    Returns:
        (str) 32 字符工具名，格式 `fn_{hash}`
    """

    key = tool_name_of(fn)
    return "fn_" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:_HASH_HEX_LEN]


# --- Param Validation --- #


def deserialize_params(call: "ToolCall", tool: "Function") -> dict[str, Any]:
    """将工具调用的原始 JSON 参数转换为经过校验的 Python 参数。"""
    # 延迟导入：error → entity → util，模块级导入会形成循环。
    from .error import ToolParamError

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
