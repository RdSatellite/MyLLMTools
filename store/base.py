# base.py (store.base) 定义数据库基础契约

from typing import Any, Protocol, runtime_checkable


# --- Data --- #


@runtime_checkable
class BaseData[T](Protocol):
    """BaseData 即所要存储的数据"""

    id: int | None  # id，未存储时，可为 None
    payload: T  # 原始数据

    def __init__(self, id: int | None, payload: T) -> None:
        """以 id 与 payload 构造数据；未存储前 id 为 None"""
        ...

    @classmethod
    def serialize_payload(cls, payload: T) -> Any:
        """序列化 payload（用于存储）"""
        raise NotImplementedError

    @classmethod
    def deserialize_payload(cls, raw: Any) -> T:
        """反序列化 payload（用于存储）"""
        raise NotImplementedError


# --- Store --- #


@runtime_checkable
class BaseStore(Protocol):
    """BaseStore 即存储后端"""

    # 作为 vectordb 时，采用 collection ，若为 rdb 则等价为 table
    def has_collection(self, name: str) -> bool:
        """检查 collection 是否存在。"""
        ...
