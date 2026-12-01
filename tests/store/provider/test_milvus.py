from pathlib import Path

import pytest

from sgllm.store.provider import milvus as milvus_mod
from sgllm.store.provider.milvus import MilvusLiteSettings, MilvusLiteStore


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
        return payload["vector"]


class FakeClient:
    def __init__(self, path: str):
        self.path = path
        self.collections = set()
        self.inserted = []
        self.deleted = []
        self.get_rows = []
        self.search_results = []

    def has_collection(self, name: str) -> bool:
        return name in self.collections

    def insert(self, collection_name, data):
        self.inserted.append((collection_name, data))
        return {"ids": [10 + i for i in range(len(data))]}

    def get(self, collection_name, ids, output_fields):
        return [row for row in self.get_rows if row["id"] in ids]

    def delete(self, collection_name, ids):
        self.deleted.append((collection_name, list(ids)))

    def search(self, **kwargs):
        self.search_args = kwargs
        return [self.search_results]


@pytest.fixture
def store(monkeypatch):
    created = {}

    def fake_client(path: str):
        client = FakeClient(path)
        created["client"] = client
        return client

    monkeypatch.setattr(milvus_mod, "MilvusClient", fake_client)

    backend = MilvusLiteStore(MilvusLiteSettings(Path("db")))
    return backend, created["client"]


def test_settings_default(tmp_path):
    settings = MilvusLiteSettings.default(tmp_path)

    assert settings.path == tmp_path / ".milvus" / "vdb.db"
    assert (tmp_path / ".milvus").is_dir()


def test_has_collection(store):
    backend, client = store
    client.collections.add("exists")

    assert backend.has_collection("exists")
    assert not backend.has_collection("missing")


def test_batch_set(store):
    backend, client = store
    items = [
        VecData(None, {"vector": [0.1, 0.2]}),
        VecData(None, {"vector": [0.3, 0.4]}),
    ]

    ids = backend.batch_set("c", items)

    assert ids == [10, 11]
    collection, rows = client.inserted[0]
    assert collection == "c"
    assert rows[0]["vector"] == [0.1, 0.2]
    assert rows[0]["payload"] == {"vector": [0.1, 0.2]}


def test_batch_set_rejects_non_vector_data(store):
    backend, _ = store

    with pytest.raises(TypeError):
        backend.batch_set("c", [object()])


def test_batch_get_by_id(store):
    backend, client = store
    client.get_rows = [
        {"id": 0, "payload": {"vector": [0.1]}, "vector": [0.1]}
    ]

    rows = backend.batch_get_by_id("c", [0], VecData)

    assert len(rows) == 1
    assert isinstance(rows[0], VecData)
    assert rows[0].id == 0
    assert rows[0].payload == {"vector": [0.1]}


def test_batch_get_by_id_missing(store):
    backend, _ = store

    with pytest.raises(KeyError):
        backend.batch_get_by_id("c", [9], VecData)


def test_delete(store):
    backend, client = store

    backend.batch_delete_by_id("c", [1, 2])

    assert client.deleted == [("c", [1, 2])]


def test_get_by_sim(store):
    backend, client = store
    client.search_results = [
        {
            "id": 0,
            "entity": {"payload": {"vector": [0.1]}},
            "distance": 0.9,
        }
    ]

    results = backend.get_by_sim("c", [0.1], VecData)

    assert len(results) == 1
    assert isinstance(results[0][0], VecData)
    assert results[0][1] == 0.9
