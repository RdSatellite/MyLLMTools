from sgllm.agent.loop import ReactContext
from sgllm.agent.loop.hooks import (
    AfterDecide,
    AfterExec,
    BeforeDecide,
    BeforeExec,
    BeforeRound,
)
from sgllm.agent.memory import AgentMemory
from sgllm.agent.memory_sync import MemorySync
from sgllm.agent.tool import ToolCallContext
from sgllm.message import AssistantMessage, UserMessage
from tests.agent.helpers import ScriptedLLM


def make_sync():
    memory = AgentMemory.default("system")
    memory.append([UserMessage("hi")])
    return MemorySync(memory), memory


def test_init_ctx_renders_memory_and_sets_cursor():
    sync, memory = make_sync()
    ctx = ReactContext.default(ScriptedLLM([]), [])

    sync.init_ctx(ctx)

    assert [m.role for m in ctx.history] == ["system", "user"]
    assert sync.cursor == 2


def test_sync_appends_new_round_messages():
    sync, memory = make_sync()
    ctx = ReactContext.default(ScriptedLLM([]), [])
    sync.init_ctx(ctx)

    round_ctx = ToolCallContext(history=list(ctx.history))
    sync.reset_cursor(ctx, round_ctx)
    round_ctx.history.append(AssistantMessage("answer"))

    sync.sync(ctx, round_ctx)

    rendered = memory.render()
    assert [m.role for m in rendered] == ["system", "user", "assistant"]
    assert rendered[-1].content == "answer"
    assert sync.cursor == 3


def test_sync_without_new_messages_is_noop():
    sync, memory = make_sync()
    ctx = ReactContext.default(ScriptedLLM([]), [])
    sync.init_ctx(ctx)
    round_ctx = ToolCallContext(history=list(ctx.history))
    sync.reset_cursor(ctx, round_ctx)

    sync.sync(ctx, round_ctx)

    assert len(memory.render()) == 2


def test_hooks_configuration():
    sync, _ = make_sync()
    hooks = sync.hooks()

    assert [type(hook) for hook in hooks] == [
        BeforeRound,
        BeforeDecide,
        AfterDecide,
        BeforeExec,
        AfterExec,
    ]
    assert [hook.priority for hook in hooks] == [-1, -1, 1, -1, 1]
