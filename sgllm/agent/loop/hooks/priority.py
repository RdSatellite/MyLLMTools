# priority.py (loop.hooks.priority) 定义 Hook 的执行顺序。

from typing import Iterable, List, Protocol


class Priority(Protocol):
    """
    表示某个对象知道自己在一组有序 Hook 中的位置。

    数值越小越先执行；优先级相同的 Hook 保持其注册时的先后顺序。
    """

    @property
    def priority(self) -> int:
        ...

    def set_priority(self, priority: int) -> None:
        ...


def sort_by_priority[T: Priority](items: Iterable[T]) -> List[T]:
    """对任何实现了 `Priority` 的对象排序：数值小的在前，相同优先级按到达顺序。"""

    return sorted(items, key=lambda item: item.priority)    # sort（TimSort）是稳定的。
