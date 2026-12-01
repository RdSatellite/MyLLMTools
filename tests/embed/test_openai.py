import pytest

from sgllm.embed import openai as oai
from sgllm.embed.openai import OpenAIEmbeddingFunction, get_embed_func


class FakeModel:
    def __init__(self):
        self.calls: list[list[str]] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [[0.1, 0.2] for _ in texts]


def test_function_delegates_to_model():
    model = FakeModel()
    fn = OpenAIEmbeddingFunction(model, 2)  # type: ignore[arg-type]

    assert fn(["a", "b"]) == [[0.1, 0.2], [0.1, 0.2]]
    assert model.calls == [["a", "b"]]


def test_get_embed_func_validates_inputs():
    with pytest.raises(ValueError):
        get_embed_func("m", 2, "", "url")

    with pytest.raises(ValueError):
        get_embed_func("m", 2, "key", "")


def test_get_embed_func_builds_model(monkeypatch):
    captured: dict = {}

    def fake_embeddings(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(oai, "OpenAIEmbeddings", fake_embeddings)

    fn = get_embed_func("m", 4, "key", "url")

    assert isinstance(fn, OpenAIEmbeddingFunction)
    assert fn.dim == 4
    assert captured == {"model": "m", "api_key": "key", "base_url": "url"}


def test_default_uses_default_configuration(monkeypatch):
    captured: dict = {}

    def fake_embeddings(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(oai, "OpenAIEmbeddings", fake_embeddings)

    fn = OpenAIEmbeddingFunction.default("key", "url")

    assert isinstance(fn, OpenAIEmbeddingFunction)
    assert fn.dim == oai._DEFAULT_DIM
    assert captured["model"] == oai._DEFAULT_MODEL
