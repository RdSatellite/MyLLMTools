from sgllm.agent.loop import ReactContext
from sgllm.agent.loop.hooks import (
    BeforeDecide,
    BeforeLoop,
    HookManager,
    RoundHook,
    sort_by_priority,
)
from sgllm.agent.tool import ToolCallContext
from tests.agent.helpers import ScriptedLLM


class Item:
    def __init__(self, priority: int):
        self._priority = priority

    @property
    def priority(self) -> int:
        return self._priority

    def set_priority(self, priority: int) -> None:
        self._priority = priority


def test_sort_by_priority_is_stable():
    items = [Item(2), Item(1), Item(1), Item(0)]

    result = sort_by_priority(items)

    assert [item.priority for item in result] == [0, 1, 1, 2]
    assert result[1] is items[1]
    assert result[2] is items[2]


def test_manager_runs_in_priority_order():
    ctx = ReactContext.default(ScriptedLLM([]), [])
    round_ctx = ToolCallContext.default()
    manager = HookManager()
    order = []

    late = BeforeDecide(lambda loop, round: order.append("late"))
    late.set_priority(2)
    early = BeforeDecide(lambda loop, round: order.append("early"))
    early.set_priority(1)

    manager.register(late, early)
    manager.invoke(BeforeDecide, ctx, round_ctx)

    assert order == ["early", "late"]


def test_round_hook_receives_round_context():
    ctx = ReactContext.default(ScriptedLLM([]), [])
    round_ctx = ToolCallContext.default()
    seen = {}

    def record(loop, round):
        seen["loop"] = loop
        seen["round"] = round

    manager = HookManager()
    manager.register(BeforeDecide(record))
    manager.invoke(BeforeDecide, ctx, round_ctx)

    assert seen["loop"] is ctx
    assert seen["round"] is round_ctx


def test_loop_hook_receives_only_loop_context():
    ctx = ReactContext.default(ScriptedLLM([]), [])
    seen = []

    manager = HookManager()
    manager.register(BeforeLoop(lambda loop: seen.append(loop)))
    manager.invoke(BeforeLoop, ctx)

    assert seen == [ctx]


def test_round_hook_is_round_hook_subclass():
    assert issubclass(BeforeDecide, RoundHook)
