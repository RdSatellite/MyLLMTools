# hybrid.py 定义混合检索（HybridSearch）相关特性。

from typing import Any, Protocol, runtime_checkable

from .text import HasText
from .vector import Vector, VectorData


# --- Data --- #


@runtime_checkable
class HybridData[T](VectorData[T], HasText, Protocol):
    """HybridData 即支持混合检索的数据。同时能够以文本和嵌入向量描述。"""
    ...


# --- Store --- #


@runtime_checkable
class HybridStore(Protocol):
    """HybridStore 表示后端支持混合检索"""

    def get_by_hybrid[T: HybridData](
        self,
        collection_name: str,
        query_text: str,
        query_vector: Vector,
        data_cls: type[T],
        limit: int = 10,
        reranker: Any = None,
        **kwargs: Any
    ) -> list[tuple[T, float]]:
        """
        获取同时按文本与向量召回、融合后最接近的 `limit` 行。

        结果按分数降序排列，索引 0 最接近。

        Args:
            collection_name: 集合名
            query_text: 查询文本
            query_vector: 查询向量
            data_cls: 数据类，必须实现 HybridData
            limit: 召回数量
            reranker: 重排处理器，根据具体实现决定
            **kwargs: 额外参数，如 where, order_by 等，根据具体实现决定

        Returns:
            [(指定类型的数据, 相似分数)]
        """
        ...
