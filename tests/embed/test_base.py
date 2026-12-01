import pytest

from sgllm.embed import BaseEmbeddingFunction


class FakeEmbedding(BaseEmbeddingFunction):
    def __init__(self, dim: int = 3, result: list[list[float]] | None = None):
        super().__init__(dim)
        self.result = result
        self.calls: list[list[str]] = []

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        if self.result is not None:
            return self.result
        return [[float(i)] * self.dim for i, _ in enumerate(texts)]


def test_exports():
    import sgllm.embed as embed

    assert embed.__all__ == ["BaseEmbeddingFunction", "Vector"]


def test_dim_property_and_validation():
    assert FakeEmbedding(dim=4).dim == 4

    with pytest.raises(ValueError):
        FakeEmbedding(dim=0)

    with pytest.raises(ValueError):
        FakeEmbedding(dim=-1)


def test_single_text_returns_vector():
    fn = FakeEmbedding(dim=2)

    result = fn("hello")

    assert result == [0.0, 0.0]
    assert fn.calls == [["hello"]]


def test_list_returns_list_of_vectors():
    fn = FakeEmbedding(dim=2)

    result = fn(["a", "b"])

    assert result == [[0.0, 0.0], [1.0, 1.0]]
    assert fn.calls == [["a", "b"]]


def test_input_validation():
    fn = FakeEmbedding()

    with pytest.raises(ValueError):
        fn("")

    with pytest.raises(ValueError):
        fn("   ")

    with pytest.raises(ValueError):
        fn([])

    with pytest.raises(TypeError):
        fn(("a",))  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        fn(["a", 1])  # type: ignore[list-item]

    with pytest.raises(ValueError):
        fn(["a", " "])


def test_output_count_mismatch():
    fn = FakeEmbedding(dim=2, result=[[0.0, 0.0]])

    with pytest.raises(RuntimeError):
        fn(["a", "b"])


def test_output_dimension_mismatch():
    fn = FakeEmbedding(dim=3, result=[[0.0, 0.0]])

    with pytest.raises(RuntimeError):
        fn("a")
