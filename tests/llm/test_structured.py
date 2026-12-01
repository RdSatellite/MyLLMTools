import pytest
from pydantic import BaseModel

from sgllm.llm.structured import StructuredHelper
from sgllm.llm.structured.json import extract_json


class Answer(BaseModel):
    summary: str
    score: int


def test_get_json_schema_contains_fields():
    schema = StructuredHelper.get_json_schema(Answer)

    assert isinstance(schema, str)
    assert schema
    assert "summary" in schema
    assert "score" in schema


def test_parse_plain_json():
    answer = StructuredHelper.parse('{"summary": "ok", "score": 1}', Answer)

    assert answer == Answer(summary="ok", score=1)


def test_parse_markdown_block():
    raw = 'prefix\n```json\n{"summary": "md", "score": 2}\n```\nsuffix'

    assert StructuredHelper.parse(raw, Answer).score == 2


def test_parse_bare_object():
    raw = 'text {"summary": "bare", "score": 3} tail'

    assert StructuredHelper.parse(raw, Answer).summary == "bare"


def test_parse_rejects_invalid_output():
    with pytest.raises(ValueError):
        StructuredHelper.parse("no json here", Answer)


def test_extract_json_returns_none_without_object():
    assert extract_json("nothing") is None
