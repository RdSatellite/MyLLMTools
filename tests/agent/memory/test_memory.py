from sgllm.agent.memory import (
    AgentMemory,
    MemoryBlock,
    SystemMemoryBlock,
    WorkMemoryBlock,
)
from sgllm.message import AssistantMessage, Role, UserMessage


class StaticBlock(MemoryBlock):
    def __init__(self, messages):
        self.messages = messages

    def get_messages(self):
        return self.messages


def test_system_memory_block_from_str():
    block = SystemMemoryBlock.from_str("system")

    messages = block.get_messages()

    assert len(messages) == 1
    assert messages[0].role == Role.SYSTEM
    assert messages[0].content == "system"


def test_work_memory_block_append_adopt_clear():
    block = WorkMemoryBlock()

    block.append([UserMessage("a")])
    assert len(block.get_messages()) == 1

    block.adopt([UserMessage("b")])
    assert block.get_messages()[0].content == "b"

    block.clear()
    assert block.get_messages() == []


def test_work_memory_default_keeps_unlimited_turns():
    block = WorkMemoryBlock.default()
    messages = []
    for i in range(30):
        messages.extend([UserMessage(f"u{i}"), AssistantMessage(f"a{i}")])

    block.append(messages)

    assert len(block.get_messages()) == 60


def test_agent_memory_default_render():
    memory = AgentMemory.default("system")

    rendered = memory.render()

    assert [m.role for m in rendered] == [Role.SYSTEM]


def test_agent_memory_append_and_render():
    memory = AgentMemory.default("system")

    memory.append([UserMessage("hi")])

    rendered = memory.render()
    assert [m.role for m in rendered] == [Role.SYSTEM, Role.USER]
    assert rendered[1].content == "hi"


def test_agent_memory_adopt():
    memory = AgentMemory.default("system")
    memory.append([UserMessage("old")])

    memory.adopt([UserMessage("new")])

    assert [m.content for m in memory.render()] == ["system", "new"]


def test_context_blocks_render_last():
    context = StaticBlock([AssistantMessage("ctx")])
    memory = AgentMemory(
        SystemMemoryBlock.from_str("system"),
        WorkMemoryBlock(),
        [context],
    )
    memory.append([UserMessage("hi")])

    rendered = memory.render()

    assert [m.role for m in rendered] == [
        Role.SYSTEM,
        Role.USER,
        Role.ASSISTANT,
    ]
    assert rendered[-1].content == "ctx"


def test_blocks_order():
    context = StaticBlock([])
    memory = AgentMemory(
        SystemMemoryBlock.from_str("system"),
        WorkMemoryBlock(),
        [context],
    )

    assert memory.blocks == [memory.system, memory.work, context]
