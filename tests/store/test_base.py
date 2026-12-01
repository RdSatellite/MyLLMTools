from sgllm.store import BaseData, BaseStore


class Data:
    def __init__(self, id, payload):
        self.id = id
        self.payload = payload

    @classmethod
    def serialize_payload(cls, payload):
        return payload

    @classmethod
    def deserialize_payload(cls, raw):
        return raw


class Store:
    def has_collection(self, name: str) -> bool:
        return name == "exists"


def test_base_data_isinstance():
    assert isinstance(Data(1, {"x": 1}), BaseData)


def test_incomplete_data_is_not_base_data():
    class Incomplete:
        id = None
        payload = None

    assert not isinstance(Incomplete(), BaseData)


def test_base_store_isinstance():
    assert isinstance(Store(), BaseStore)

    class NoStore:
        pass

    assert not isinstance(NoStore(), BaseStore)
