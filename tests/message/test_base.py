from sgllm.message import (
    AssistantMessage,
    BaseMessage,
    Role,
    SystemMessage,
    UserMessage,
)


def test_role_values():
    assert Role.SYSTEM == "system"
    assert Role.USER == "user"
    assert Role.ASSISTANT == "assistant"
    assert Role.TOOL == "tool"
    assert isinstance(Role.SYSTEM, str)


def test_concrete_message_roles_and_contents():
    assert SystemMessage("s").role == Role.SYSTEM
    assert UserMessage("u").role == Role.USER
    assert AssistantMessage("a").role == Role.ASSISTANT

    assert SystemMessage("s").content == "s"
    assert UserMessage("u").content == "u"
    assert AssistantMessage("a").content == "a"


def test_format():
    assert SystemMessage("hi").format() == "system: hi"
    assert UserMessage("hi").format() == "user: hi"
    assert AssistantMessage("").format() == "assistant: "


def test_default_to_dict():
    assert SystemMessage("hi").to_dict() == {
        "role": "system",
        "content": "hi",
    }
    assert UserMessage("hi").to_dict() == {
        "role": "user",
        "content": "hi",
    }


def test_subclasses_are_base_messages():
    assert isinstance(SystemMessage("s"), BaseMessage)
    assert isinstance(UserMessage("u"), BaseMessage)
    assert isinstance(AssistantMessage("a"), BaseMessage)
