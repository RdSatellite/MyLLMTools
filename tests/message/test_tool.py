from sgllm.message import Role, ToolCallMessage, ToolMessage


def test_tool_message():
    message = ToolMessage("c1", "result")

    assert message.role == Role.TOOL
    assert message.content == "result"
    assert message.tool_call_id == "c1"
    assert message.format() == "tool[c1]: result"
    assert message.to_dict() == {
        "role": "tool",
        "tool_call_id": "c1",
        "content": "result",
    }


def test_tool_call_message_defaults():
    calls = [{"id": "c1", "type": "function"}]
    message = ToolCallMessage(calls)

    assert message.role == Role.ASSISTANT
    assert message.content is None
    assert message.tool_calls == calls
    assert message.to_dict() == {
        "role": "assistant",
        "content": None,
        "tool_calls": calls,
    }


def test_tool_call_message_copies_input_list():
    calls = [{"id": "c1"}]
    message = ToolCallMessage(calls)

    calls.append({"id": "c2"})

    assert message.tool_calls == [{"id": "c1"}]


def test_tool_call_message_with_content():
    message = ToolCallMessage([{"id": "c1"}], content="thinking")

    assert message.content == "thinking"
    assert message.to_dict()["content"] == "thinking"
