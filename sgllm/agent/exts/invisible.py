# invisible.py (exts.invisible) 提供某些对模型不可见的工具支持

from typing import Protocol, runtime_checkable

from ..loop import ReactContext
from ..loop.hooks import AfterDecide, BeforeDecide, Hook
from ..tool import ToolCallContext


_SHOWN_TOOLS = "invisible.shown_tools"  # 暂存完整工具集时使用的工具键


@runtime_checkable
class Invisable(Protocol):
    """Invisable 标记工具是否对模型可见"""

    def set_visable(self, visable: bool) -> None:
        """设置可见性"""
        ...

    def get_visable(self) -> bool:
        """获得工具可见性"""
        ...

    @property
    def visable(self) -> bool:
        """获得工具可见性，等价于 get_visable"""
        return self.get_visable()


def get_invisible_hooks() -> list[Hook]:
    """获得 Invisable 需要注册的 Hooks"""

    def hide(ctx: ReactContext, round_ctx: ToolCallContext) -> None:
        """将设为 Invisable 的工具隐藏"""

        round_ctx.extra[_SHOWN_TOOLS] = ctx.tools
        ctx.tools = [
            tool for tool in ctx.tools
            if not isinstance(tool, Invisable) or tool.visable
        ]

    def show(ctx: ReactContext, round_ctx: ToolCallContext) -> None:
        """恢复完整工具集，使不可见的工具仍然可以按名调用"""

        ctx.tools = round_ctx.extra.pop(_SHOWN_TOOLS)

    hooks: list[Hook] = [
        BeforeDecide(hide),
        AfterDecide(show),
    ]
    return hooks
