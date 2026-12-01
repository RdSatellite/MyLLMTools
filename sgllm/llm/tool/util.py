# util.py (llm.tool.util) 提供若干工具函数

import hashlib

from typing import Any, Callable, get_origin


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
    """限定名，将`.`替换为`_`（部分 provider 会拒绝 `.`）"""

    # 对于较长的 tool_name，应当使用 hashed_tool_name_of
    return f"{fn.__module__}.{fn.__qualname__}".replace(".", "_")


_HASH_HEX_LEN = 29

def hashed_tool_name_of(fn: Callable) -> str:
    """
    使用限定名的 SHA-256 摘要生成定长工具名

    Args:
        fn (Callable): 原始 Python 可调用对象
    
    Returns:
        (str) 32 字符工具名，格式 `fn_{hash}`
    """

    key = tool_name_of(fn)
    return "fn_" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:_HASH_HEX_LEN]
