from sgllm.agent.tool import ToolCallContext
from sgllm.message import UserMessage


def test_default_context():
    ctx = ToolCallContext.default()

    assert ctx.history == []
    assert ctx.extra == {}


def test_extra_is_isolated():
    first = ToolCallContext.default()
    second = ToolCallContext.default()

    first.extra["decision"] = object()

    assert second.extra == {}


def test_history_is_mutable():
    ctx = ToolCallContext.default()
    message = UserMessage("hi")

    ctx.history.append(message)

    assert ctx.history == [message]
