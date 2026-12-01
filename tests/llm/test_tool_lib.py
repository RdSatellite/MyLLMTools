import pytest

from sgllm.llm.tool import Function, ToolCall, ToolCallDecision, deserialize_params
from sgllm.llm.tool.entity import Parameters, Property
from sgllm.llm.tool.error import ToolParamError


def echo(a: int) -> int:
    return a


def make_tool() -> Function:
    return Function(
        "echo",
        "echo one integer",
        Parameters({"a": Property("integer", "a")}, ["a"]),
        echo,
    )


def test_decision_empty():
    decision = ToolCallDecision.empty()

    assert decision.calls == []
    assert decision.finish_reason == ""


def test_deserialize_valid_params():
    result = deserialize_params(ToolCall("c1", "echo", '{"a": 3}'), make_tool())

    assert result == {"a": 3}


def test_deserialize_invalid_json():
    with pytest.raises(ToolParamError):
        deserialize_params(ToolCall("c1", "echo", "not json"), make_tool())


def test_deserialize_rejects_non_object():
    with pytest.raises(ToolParamError):
        deserialize_params(ToolCall("c1", "echo", "[]"), make_tool())


def test_deserialize_rejects_unknown_param():
    with pytest.raises(ToolParamError):
        deserialize_params(ToolCall("c1", "echo", '{"b": 1}'), make_tool())


def test_deserialize_rejects_missing_param():
    with pytest.raises(ToolParamError):
        deserialize_params(ToolCall("c1", "echo", "{}"), make_tool())


def test_deserialize_rejects_type_mismatch():
    with pytest.raises(ToolParamError):
        deserialize_params(ToolCall("c1", "echo", '{"a": true}'), make_tool())


def test_param_error_is_value_error():
    with pytest.raises(ValueError):
        deserialize_params(ToolCall("c1", "echo", "[]"), make_tool())
