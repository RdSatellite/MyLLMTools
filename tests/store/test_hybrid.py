from sgllm.store import HybridData, HybridStore


class HybridItem:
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
        return [0.1]

    @classmethod
    def get_text(cls, payload) -> str:
        return str(payload)

    @classmethod
    def text_column(cls) -> str:
        return "text"


class HybridBackend:
    def get_by_hybrid(
        self, collection_name, query_text, query_vector, data_cls,
        limit=10, reranker=None,
    ):
        return []


def test_hybrid_data_isinstance():
    assert isinstance(HybridItem(1, {}), HybridData)

    class VectorOnly:
        id = 1
        payload = {}

        @classmethod
        def serialize_payload(cls, payload):
            return payload

        @classmethod
        def deserialize_payload(cls, raw):
            return raw

        @classmethod
        def get_vector(cls, payload):
            return []

    assert not isinstance(VectorOnly(), HybridData)


def test_hybrid_store_isinstance():
    assert isinstance(HybridBackend(), HybridStore)

    class NoStore:
        pass

    assert not isinstance(NoStore(), HybridStore)
