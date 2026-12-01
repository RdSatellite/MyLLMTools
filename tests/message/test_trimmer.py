import math

import pytest

from sgllm.message import (
    AssistantMessage,
    MessageTrimmer,
    SystemMessage,
    ToolCallMessage,
    UserMessage,
)
from sgllm.message.trimmer import (
    DEFAULT_CAP_TOKENS,
    DEFAULT_CAP_TURNS,
    _turns,
    message_text,
)


def build_turns(count: int, size: int = 8) -> list:
    messages = [SystemMessage("system")]
    for i in range(count):
        messages.append(UserMessage(f"user-{i}-" + "x" * size))
        messages.append(AssistantMessage(f"answer-{i}-" + "y" * size))
    return messages


def test_default_configuration():
    trimmer = MessageTrimmer.default()

    assert trimmer.cap_turns == DEFAULT_CAP_TURNS
    assert trimmer.cap_tokens == DEFAULT_CAP_TOKENS


def test_cap_validation():
    with pytest.raises(ValueError):
        MessageTrimmer(0, 10)

    with pytest.raises(ValueError):
        MessageTrimmer(1, 0)

    trimmer = MessageTrimmer(1, 10)
    with pytest.raises(ValueError):
        trimmer.set_cap_turns(0)

    with pytest.raises(ValueError):
        trimmer.set_cap_tokens(0)

    trimmer.set_cap_turns(math.inf)
    assert trimmer.cap_turns == math.inf


def test_trim_by_turns_keeps_system_and_latest_turn():
    messages = build_turns(3)
    trimmer = MessageTrimmer(1, DEFAULT_CAP_TOKENS)

    result = trimmer.trim(messages)

    assert isinstance(result[0], SystemMessage)
    assert _turns(result) == 1
    assert result[-2].content.startswith("user-2-")


def test_infinite_turns_keeps_everything_under_token_cap():
    messages = build_turns(3)
    trimmer = MessageTrimmer(math.inf, DEFAULT_CAP_TOKENS)

    assert trimmer.trim(messages) == messages


def test_trim_by_tokens_reduces_to_one_turn():
    messages = build_turns(3)
    trimmer = MessageTrimmer(math.inf, 1)

    result = trimmer.trim(messages)

    assert _turns(result) == 1
    assert isinstance(result[0], SystemMessage)


def test_trim_empty_and_system_only():
    trimmer = MessageTrimmer(1, 100)

    assert trimmer.trim([]) == []

    system_only = [SystemMessage("s")]
    assert trimmer.trim(system_only) is system_only


def test_message_text_includes_tool_calls():
    message = ToolCallMessage([{"id": "c1"}], content="thinking")

    text = message_text(message)

    assert "thinking" in text
    assert '"id": "c1"' in text
