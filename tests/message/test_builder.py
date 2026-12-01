from sgllm.message import (
    AssistantMessage,
    MessagesBuilder,
    Role,
    SystemMessage,
    ToolCallMessage,
    ToolMessage,
    UserMessage,
)


def test_build_appends_in_order():
    builder = MessagesBuilder.from_empty()
    result = (
        builder.system("s")
        .user("u")
        .ai("a")
        .ai_calls([{"id": "c1"}], content="thinking")
        .tool("c1", "result")
        .build()
    )

    assert [m.role for m in result] == [
        Role.SYSTEM,
        Role.USER,
        Role.ASSISTANT,
        Role.ASSISTANT,
        Role.TOOL,
    ]
    assert isinstance(result[0], SystemMessage)
    assert isinstance(result[1], UserMessage)
    assert isinstance(result[2], AssistantMessage)
    assert isinstance(result[3], ToolCallMessage)
    assert isinstance(result[4], ToolMessage)


def test_from_messages_keeps_initial_messages():
    initial = [SystemMessage("s")]
    builder = MessagesBuilder.from_messages(initial)
    result = builder.user("u").build()

    assert result[0] is initial[0]
    assert len(initial) == 1
    assert initial[0].format() == "system: s"
    assert len(result) == 2


def test_build_is_repeatable():
    builder = MessagesBuilder.from_empty().user("u")

    first = builder.build()
    second = builder.build()

    assert first == second
    assert first is not second


def test_from_empty():
    assert MessagesBuilder.from_empty().build() == []
