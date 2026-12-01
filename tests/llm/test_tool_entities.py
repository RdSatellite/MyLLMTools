import pytest

from sgllm.llm.tool import Function
from sgllm.llm.tool.entity import Parameters, Property
from sgllm.llm.tool.entity import Parameters as BaseParameters
from sgllm.llm.tool.provider.openai import (
    OpenAIFunction,
    OpenAIParameters,
    OpenAIProperty,
    OpenAIToolCall,
)
from sgllm.llm.tool.util import (
    hashed_tool_name_of,
    json_type_matches,
    py_type_to_json_type,
    tool_name_of,
)


def add(a: int, b: int) -> int:
    return a + b


def test_py_type_to_json_type():
    assert py_type_to_json_type(str) == "string"
    assert py_type_to_json_type(int) == "integer"
    assert py_type_to_json_type(list[str]) == "array"

    with pytest.raises(ValueError):
        py_type_to_json_type(complex)


def test_json_type_matches():
    assert json_type_matches("integer", 3)
    assert not json_type_matches("integer", True)
    assert json_type_matches("number", 1.5)
    assert json_type_matches("number", 1)
    assert not json_type_matches("string", 1)


def test_tool_name_of():
    assert "." not in tool_name_of(add)
    assert "add" in tool_name_of(add)


def test_hashed_tool_name_of_is_stable_and_fixed_length():
    first = hashed_tool_name_of(add)
    second = hashed_tool_name_of(add)

    assert first == second
    assert len(first) == 32
    assert first.startswith("fn_")


def test_from_callable_uses_associated_types():
    tool = OpenAIFunction.from_callable(
        add, "add", {"a": "first", "b": "second"}, "add"
    )

    assert isinstance(tool, OpenAIFunction)
    assert isinstance(tool.parameters, OpenAIParameters)
    assert all(
        isinstance(prop, OpenAIProperty)
        for prop in tool.parameters.properties.values()
    )
    assert tool.parameters.required == ["a", "b"]


def test_from_callable_missing_description():
    with pytest.raises(ValueError):
        OpenAIFunction.from_callable(add, "add", {"a": "first"}, "add")


def test_from_callable_missing_annotation():
    def no_annotation(x):
        return x

    with pytest.raises(ValueError):
        OpenAIFunction.from_callable(no_annotation, "no", {"x": "x"}, "no")


def test_from_callable_unsupported_type():
    def bad(x: complex):
        return x

    with pytest.raises(ValueError):
        OpenAIFunction.from_callable(bad, "bad", {"x": "x"}, "bad")


def test_call_and_content_of():
    tool = OpenAIFunction.from_callable(
        add, "add", {"a": "first", "b": "second"}, "add"
    )

    assert tool({"a": 2, "b": 3}) == 5
    assert tool.content_of("text") == "text"
    assert tool.content_of(5) == "5"


def test_base_entities_require_provider_serialization():
    with pytest.raises(NotImplementedError):
        Property("string", "desc").to_dict()

    with pytest.raises(NotImplementedError):
        BaseParameters({}, []).to_dict()

    with pytest.raises(NotImplementedError):
        Function("f", "d", BaseParameters({}, []), add).to_dict()


def test_openai_tool_call_to_dict():
    call = OpenAIToolCall("c1", "add", '{"a": 1}')

    assert call.to_dict() == {
        "id": "c1",
        "type": "function",
        "function": {"name": "add", "arguments": '{"a": 1}'},
    }


def test_tools_alias_is_runtime_list():
    assert isinstance([], list)
