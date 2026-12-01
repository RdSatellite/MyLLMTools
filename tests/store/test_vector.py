import pytest

from sgllm.store import HasVector, VectorData, VectorStore, require_vector_data


class VecData:
    def __init__(self, id, payload):
        self.id = id
        self.payload = payload

    @classmethod
    def serialize_payload(cls, payload):
        return payload

    @classmethod
    def deserialize_payload(cls, raw):
        return raw

    @classmethod
    def get_vector(cls, payload):
        return [0.1, 0.2]


class OnlyVector:
    @classmethod
    def get_vector(cls, payload):
        return [0.0]


class VectorBackend:
    def get_by_sim(self, collection_name, query_vector, data_cls, limit=10):
        return []


def test_has_vector_isinstance():
    assert isinstance(OnlyVector(), HasVector)

    class NoVector:
        pass

    assert not isinstance(NoVector(), HasVector)


def test_vector_data_isinstance():
    assert isinstance(VecData(1, {}), VectorData)


def test_require_vector_data_accepts_structural_match():
    require_vector_data(VecData)


def test_require_vector_data_rejects_incomplete_class():
    class Incomplete:
        @classmethod
        def get_vector(cls, payload):
            return []

    with pytest.raises(TypeError):
        require_vector_data(Incomplete)


def test_vector_store_isinstance():
    assert isinstance(VectorBackend(), VectorStore)

    class NoStore:
        pass

    assert not isinstance(NoStore(), VectorStore)
