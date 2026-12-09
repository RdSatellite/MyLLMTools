# vector.py 定义 vectordb 的向量特性

from typing import Any, Protocol, runtime_checkable

from .base import BaseData


# 类型别名
Vector = list[float]


# --- Data --- #


@runtime_checkable
class HasVector(Protocol):
    """HasVector 表示数据可以被嵌入向量表示"""

    @classmethod
    def get_vector(cls, payload: Any) -> Vector:
        """获取嵌入向量"""
        raise NotImplementedError


@runtime_checkable
class VectorData[T](BaseData[T], HasVector, Protocol):
    ...


# --- Store --- #


@runtime_checkable
class VectorStore(Protocol):
    """VectorStore 的存储契约"""

    def get_by_sim[T: VectorData](
        self,
        collection_name: str,
        query_vector: Vector,
        data_cls: type[T],
        limit: int = 10,
        **kwargs: Any,
    ) -> list[tuple[T, float]]:
        """
        获取与 `query_vector` 最相似的 `limit` 条记录。

        返回 `(数据, 相似度)` 列表，应认为分数越高越相似。

        Args:
            collection_name: 集合名
            query_vector: 查询向量
            data_cls: 数据类，应为实现了 VectorData 的类
            limit: 召回数量
            **kwargs: 额外参数，如 where, order_by, 应由具体实现决定
        
        Returns:
            [(指定类型的数据，相似度分数)]
        """
        ...


def require_vector_data(data_cls: type) -> None:
    """检查数据类是否实现了 VectorData 的结构要求"""
    required = ("serialize_payload", "deserialize_payload", "get_vector")

    if not all(callable(getattr(data_cls, name, None)) for name in required):
        raise TypeError(
            f"data_cls must implement VectorData, got {data_cls.__name__}"
        )
