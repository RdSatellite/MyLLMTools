import pytest

from sgllm.agent.loop import ReactContext, get_cancel_hooks, react_loop
from sgllm.agent.loop.hooks import (
    AfterDecide,
    AfterLoop,
    AfterRound,
    BeforeLoop,
    BeforeRound,
    HookManager,
)
from sgllm.agent.tool import ToolCallContext
from sgllm.message import ToolMessage, UserMessage
from tests.agent.helpers import (
    ScriptedLLM,
    make_add_tool,
    prose,
    tool_calls,
)


def make_ctx(llm, tools=None):
    ctx = ReactContext.default(llm, tools or [])
    ctx.history.append(UserMessage("hi"))
    return ctx


def test_react_loop_simple_answer():
    llm = ScriptedLLM([prose("hello")])
    ctx = make_ctx(llm)

    result = react_loop(ctx, HookManager())

    assert result is ctx
    assert ctx.reply_text == "hello"
    assert [m.role for m in ctx.history] == ["user", "assistant"]


def test_react_loop_executes_tool_calls():
    llm = ScriptedLLM(
        [
            tool_calls(("c1", "add", '{"a": 2, "b": 3}')),
            prose("5"),
        ]
    )
    ctx = make_ctx(llm, [make_add_tool(llm)])

    react_loop(ctx, HookManager())

    assert ctx.reply_text == "5"
    receipts = [m for m in ctx.history if isinstance(m, ToolMessage)]
    assert len(receipts) == 1
    assert receipts[0].content == "5"


def test_react_loop_unknown_tool_receipt():
    llm = ScriptedLLM(
        [
            tool_calls(("c1", "missing", "{}")),
            prose("done"),
        ]
    )
    ctx = make_ctx(llm)

    react_loop(ctx, HookManager())

    receipts = [m for m in ctx.history if isinstance(m, ToolMessage)]
    assert len(receipts) == 1
    assert "no such tool" in receipts[0].content
    assert ctx.reply_text == "done"


def test_react_loop_max_steps():
    llm = ScriptedLLM([tool_calls(("c1", "add", '{"a": 1, "b": 2}'))])
    ctx = make_ctx(llm, [make_add_tool(llm)])
    ctx.max_steps = 1

    with pytest.raises(RuntimeError):
        react_loop(ctx, HookManager())


def test_react_loop_cancellation():
    llm = ScriptedLLM([])
    ctx = make_ctx(llm)
    manager = HookManager()
    manager.register(*get_cancel_hooks())
    manager.register(BeforeRound(lambda loop: setattr(loop, "running", False)))

    result = react_loop(ctx, manager)

    assert result is ctx
    assert ctx.reply_text == ""
    assert [m.role for m in ctx.history] == ["user"]


def test_react_loop_triggers_loop_hooks():
    llm = ScriptedLLM([prose("ok")])
    ctx = make_ctx(llm)
    manager = HookManager()
    events = []

    manager.register(BeforeLoop(lambda loop: events.append("before")))
    manager.register(AfterRound(lambda loop: events.append("round")))
    manager.register(AfterLoop(lambda loop: events.append("after")))

    react_loop(ctx, manager)

    assert events == ["before", "round", "after"]


def test_decision_is_stored_on_round_context():
    llm = ScriptedLLM([prose("ok")])
    ctx = make_ctx(llm)
    manager = HookManager()
    seen = {}

    def capture(loop, round):
        seen["round"] = round
        seen["decision"] = round.extra.get("decision")

    manager.register(AfterDecide(capture))
    manager.register(AfterRound(lambda loop: seen.update(done=True)))

    react_loop(ctx, manager)

    assert isinstance(seen["round"], ToolCallContext)
    assert seen.get("done") is True
