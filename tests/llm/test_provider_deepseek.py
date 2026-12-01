from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from sgllm.llm.provider.deepseek import (
    ChatSettings,
    DeepSeek,
    Model,
    ReasoningEffort,
    ThinkingType,
)
from sgllm.llm.tool import ToolCallLLM
from sgllm.llm.tool.provider.openai import OpenAIFunction, OpenAIToolCall


class FakeCompletions:
    def __init__(self, response):
        self.response = response
        self.params = None

    def create(self, **params):
        self.params = params
        return self.response


def make_llm(
    content: str | None = None,
    tool_calls=None,
    finish_reason: str = "stop",
) -> tuple[DeepSeek, FakeCompletions]:
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=content,
                    tool_calls=tool_calls,
                ),
                finish_reason=finish_reason,
            )
        ]
    )
    completions = FakeCompletions(response)
    llm = DeepSeek("sk-test")
    llm.client = SimpleNamespace(
        chat=SimpleNamespace(completions=completions)
    )
    return llm, completions


def test_chat_settings_default():
    settings = ChatSettings.default()

    assert settings.model == Model.DEEPSEEK_FLASH
    assert settings.stream is False
    assert settings.reasoning_effort == ReasoningEffort.LOW
    assert settings.thinking_type == ThinkingType.DISABLED


def test_associated_tool_types():
    assert DeepSeek.tool_type() is OpenAIFunction
    assert DeepSeek.call_type() is OpenAIToolCall


def test_send_returns_content():
    llm, completions = make_llm(content="hello")

    reply = llm.send({"messages": []})

    assert reply == "hello"
    assert completions.params["extra_body"] == {
        "thinking": {"type": "disabled"}
    }


def test_send_rejects_streaming():
    llm, _ = make_llm(content="hello")

    with pytest.raises(NotImplementedError):
        llm.send({"messages": []}, stream=True)


def test_decide_callings_parses_tool_calls():
    call = SimpleNamespace(
        type="function",
        id="c1",
        function=SimpleNamespace(name="add", arguments='{"a": 1, "b": 2}'),
    )
    llm, _ = make_llm(tool_calls=[call], finish_reason="tool_calls")

    decision = llm.decide_callings({"messages": [], "tools": []})

    assert decision.finish_reason == "tool_calls"
    assert len(decision.calls) == 1
    assert isinstance(decision.calls[0], OpenAIToolCall)
    assert decision.calls[0].name == "add"


def test_decide_callings_rejects_unsupported_call_type():
    call = SimpleNamespace(
        type="other",
        id="c1",
        function=SimpleNamespace(name="add", arguments="{}"),
    )
    llm, _ = make_llm(tool_calls=[call])

    with pytest.raises(ValueError):
        llm.decide_callings({"messages": [], "tools": []})


def test_send_structured_parses_output():
    class Answer(BaseModel):
        summary: str
        score: int

    llm, _ = make_llm(content='{"summary": "ok", "score": 4}')

    answer = llm.send_structured(
        {"messages": [], "schema": Answer}
    )

    assert answer == Answer(summary="ok", score=4)


def test_isinstance_tool_call_llm():
    llm, _ = make_llm(content="x")

    assert isinstance(llm, ToolCallLLM)
