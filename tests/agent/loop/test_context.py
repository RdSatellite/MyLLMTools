from sgllm.agent.loop import ReactContext
from sgllm.agent.loop.context import _DEFAULT_MAX_STEPS
from sgllm.message import UserMessage
from tests.agent.helpers import ScriptedLLM, make_add_tool


def test_default_context():
    llm = ScriptedLLM([])
    tools = [make_add_tool(llm)]
    ctx = ReactContext.default(llm, tools)

    assert ctx.history == []
    assert ctx.llm is llm
    assert ctx.tools is tools
    assert ctx.running is True
    assert ctx.max_steps == _DEFAULT_MAX_STEPS
    assert ctx.reply_text == ""
    assert ctx.extra == {}


def test_extra_is_isolated_per_context():
    llm = ScriptedLLM([])
    first = ReactContext.default(llm, [])
    second = ReactContext.default(llm, [])

    first.extra["decision"] = object()

    assert second.extra == {}


def test_history_is_mutable():
    llm = ScriptedLLM([])
    ctx = ReactContext.default(llm, [])
    message = UserMessage("hi")

    ctx.history.append(message)

    assert ctx.history == [message]
