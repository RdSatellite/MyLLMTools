# alias.py (utils.alias) 定义 alias 工具，用于参数含 uuid 等场景的转换

from typing import Mapping, Iterator, Protocol, runtime_checkable


class BiTable[K, V]:
    """BiTable 是双射表"""

    def __init__(self) -> None:
        self._k2v: dict[K, V] = {}
        self._v2k: dict[V, K] = {}

    def k2t(self, key: K) -> tuple[K, V]:
        """从 key 获取 kv tuple"""
        if key not in self._k2v:
            raise KeyError(f"not such key: {key}")

        return key, self._k2v[key]

    def v2t(self, value: V) -> tuple[K, V]:
        """从 value 获取 kv tuple"""
        if value not in self._v2k:
            raise KeyError(f"not such value: {value}")

        return self._v2k[value], value

    def put(self, key: K, value: V) -> None:
        """存放一个 kv 对"""

        # Corruption check
        if key in self._k2v:
            raise ValueError(f"key {key} already exists")
        if value in self._v2k:
            raise ValueError(f"value {value} already exists")

        self._k2v[key] = value
        self._v2k[value] = key

    def remove(self, key: K, value: V) -> None:
        """
        删去一个 kv 对

        应当完整给出 (key, value)，以确保调用方对于要删去对象的完整了解

        Args:
            key: 要删去的 key
            value: 要删去的 value
        """

        # Existence check
        ek, ev = self.k2t(key)
        # NOTE: k2t() raises KeyError when key is absent

        if ev != value:
            raise ValueError(f"kv pair mismatch {key}:{value}, existing {ek}:{ev}")

        del self._k2v[key]
        del self._v2k[value]


@runtime_checkable
class HasAlias(Protocol):
    """HasAlias 指出此类型具备 Alias 类型"""

    @classmethod
    def prefix(cls) -> str:
        """
        返回此类型在 AliasTable 中的前缀
        
        前缀类型必须是单字符 A-Z 或 a-z，否则会被拦截
        """
        ...


class AliasTable(Mapping[HasAlias, str]):
    """AliasTable 是别名表，为特定类型注册并维护别名"""

    def __init__(self) -> None:
        self._bitable = BiTable[HasAlias, str]()
        self._counters: dict[str, int] = {}

    @staticmethod
    def _format_alias(prefix: str, n: int) -> str:
        """按照格式得到 alias"""
        return f"{prefix}{n}"

    @staticmethod
    def _check_prefix(prefix: str) -> None:
        """检查 prefix 格式"""
        if not (prefix.isascii() and prefix.isalpha()):
            raise ValueError(
                f"invalid alias prefix {prefix!r}: only A-Z and a-z are allowed"
            )

    # --- Override Mapping --- #

    def __getitem__(self, key: HasAlias) -> str:
        _, alias = self._bitable.k2t(key)

        return alias

    def __iter__(self) -> Iterator[HasAlias]:
        return iter(self._bitable._k2v)

    def __len__(self) -> int:
        return len(self._bitable._k2v)

    # --- Apis --- #

    def put(self, obj: HasAlias) -> str:
        """
        登录 obj，返回分配得到的 alias (str)
        
        Args:
            obj: 要注册的实例对象

        Returns:
            (str) 分配所得 alias
        """ 

        # Registered
        if obj in self._bitable._k2v:
            return self._bitable._k2v[obj]

        prefix = obj.prefix()
        self._check_prefix(prefix)
        n = self._counters.get(prefix, 0) + 1
        alias = self._format_alias(prefix, n)

        self._bitable.put(obj, alias)
        self._counters[prefix] = n

        return alias

    def resolve(self, alias: str) -> HasAlias:
        """根据 alias 解析原始对象"""
        obj, _ = self._bitable.v2t(alias)

        return obj
