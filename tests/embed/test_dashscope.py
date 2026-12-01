import pytest

from sgllm.embed import dashscope as dsc
from sgllm.embed.dashscope import (
    DashScopeEmbeddingFunction,
    DashScopeEmbeddings,
    get_embed_func,
)


class FakeModel:
    def __init__(self):
        self.calls: list[list[str]] = []

    def encode(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [[0.5, 0.5] for _ in texts]


def test_function_delegates_to_model():
    model = FakeModel()
    fn = DashScopeEmbeddingFunction(model, 2)  # type: ignore[arg-type]

    assert fn(["a", "b"]) == [[0.5, 0.5], [0.5, 0.5]]
    assert model.calls == [["a", "b"]]


def test_get_embed_func_validates_inputs():
    with pytest.raises(ValueError):
        get_embed_func("m", 2, "", "url")

    with pytest.raises(ValueError):
        get_embed_func("m", 2, "key", "")


def test_get_embed_func_builds_model():
    fn = get_embed_func("m", 4, "key", "url", timeout=5.0)

    assert isinstance(fn, DashScopeEmbeddingFunction)
    assert fn.dim == 4
    assert fn.model.model == "m"
    assert fn.model.api_key == "key"
    assert fn.model.base_url == "url"
    assert fn.model.timeout == 5.0


def test_default_uses_default_configuration():
    fn = DashScopeEmbeddingFunction.default("key", "url")

    assert isinstance(fn, DashScopeEmbeddingFunction)
    assert fn.dim == dsc._DEFAULT_DIM
    assert fn.model.model == dsc._DEFAULT_MODEL
    assert fn.model.timeout == dsc._DEFAULT_TIMEOUT


def test_encode_posts_and_parses_response(monkeypatch):
    captured: dict = {}

    class FakeResponse:
        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict:
            return {"output": {"embeddings": [{"embedding": [0.1, 0.2]}]}}

    def fake_post(*args, **kwargs) -> FakeResponse:
        captured["args"] = args
        captured["kwargs"] = kwargs
        return FakeResponse()

    monkeypatch.setattr(dsc.requests, "post", fake_post)

    model = DashScopeEmbeddings("m", "key", "url", timeout=5.0)

    assert model.encode(["x"]) == [[0.1, 0.2]]
    assert captured["kwargs"]["headers"]["Authorization"] == "Bearer key"
    assert captured["kwargs"]["json"] == {
        "model": "m",
        "input": {"texts": ["x"]},
    }
    assert captured["kwargs"]["timeout"] == 5.0
