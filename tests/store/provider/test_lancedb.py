import json
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pytest

from sgllm.store.provider import lancedb as lancedb_mod
from sgllm.store.provider.lancedb import LanceDBSettings, LanceDBStore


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


class TextVecData(VecData):
    @classmethod
    def get_text(cls, payload) -> str:
        return payload["text"]

    @classmethod
    def text_column(cls) -> str:
        return "text"


def make_arrow(rows):
    return pa.table(
        {
            "id": pa.array([row["id"] for row in rows], type=pa.int64()),
            "payload": pa.array(
                [row["payload"] for row in rows], type=pa.string()
            ),
            "vector": pa.array(
                [row["vector"] for row in rows], type=pa.list_(pa.float64())
            ),
        }
    )


class FakeSearch:
    def __init__(self, rows):
        self.rows = rows
        self.calls = []

    def metric(self, value):
        self.calls.append(("metric", value))
        return self

    def limit(self, value):
        self.calls.append(("limit", value))
        return self

    def vector(self, value):
        self.calls.append(("vector", value))
        return self

    def text(self, value):
        self.calls.append(("text", value))
        return self

    def rerank(self, value):
        self.calls.append(("rerank", value))
        return self

    def to_list(self):
        return self.rows


class FakeTable:
    def __init__(self, rows=None, names=("id", "payload", "vector")):
        self.rows = list(rows or [])
        self.names = list(names)
        self.schema = SimpleNamespace(names=self.names)
        self.added = []
        self.deleted = []
        self.search_rows = []
        self.last_search = None

    def to_arrow(self):
        return make_arrow(self.rows)

    def add(self, rows):
        self.added.extend(rows)

    def delete(self, predicate):
        self.deleted.append(predicate)

    def search(self, *args, **kwargs):
        self.last_search = (args, kwargs)
        return FakeSearch(self.search_rows)


class FakeClient:
    def __init__(self, table):
        self.table = table

    def __contains__(self, name):
        return name == "exists"

    def open_table(self, name):
        return self.table


@pytest.fixture
def store(monkeypatch):
    table = FakeTable()
    client = FakeClient(table)

    monkeypatch.setattr(
        lancedb_mod.lancedb, "connect", lambda path: client
    )

    return LanceDBStore(LanceDBSettings(Path("db"))), table


def test_settings_default(tmp_path):
    settings = LanceDBSettings.default(tmp_path)

    assert settings.path == tmp_path / ".lancedb"
    assert settings.path.is_dir()


def test_has_collection(store):
    backend, _ = store

    assert backend.has_collection("exists")
    assert not backend.has_collection("missing")


def test_batch_set_builds_rows(store):
    backend, table = store
    items = [
        VecData(None, {"vector": [0.1, 0.2]}),
        VecData(None, {"vector": [0.3, 0.4]}),
    ]

    ids = backend.batch_set("c", items)

    assert ids == [0, 1]
    assert table.added[0]["id"] == 0
    assert table.added[0]["vector"] == [0.1, 0.2]
    assert json.loads(table.added[0]["payload"]) == {
        "vector": [0.1, 0.2]
    }


def test_batch_set_with_text(monkeypatch):
    table = FakeTable(names=("id", "payload", "vector", "text"))
    client = FakeClient(table)
    monkeypatch.setattr(
        lancedb_mod.lancedb, "connect", lambda path: client
    )
    backend = LanceDBStore(LanceDBSettings(Path("db")))

    backend.batch_set(
        "c", [TextVecData(None, {"vector": [0.1], "text": "hello"})]
    )

    assert table.added[0]["text"] == "hello"


def test_batch_set_rejects_non_vector_data(store):
    backend, _ = store

    with pytest.raises(TypeError):
        backend.batch_set("c", [object()])


def test_batch_set_rejects_mixed_classes(store):
    backend, _ = store

    with pytest.raises(TypeError):
        backend.batch_set(
            "c",
            [
                VecData(None, {"vector": [0.1]}),
                TextVecData(None, {"vector": [0.2], "text": "x"}),
            ],
        )


def test_batch_get_by_id(monkeypatch):
    table = FakeTable(
        rows=[
            {
                "id": 0,
                "payload": json.dumps({"vector": [0.1]}),
                "vector": [0.1],
            }
        ]
    )
    client = FakeClient(table)
    monkeypatch.setattr(
        lancedb_mod.lancedb, "connect", lambda path: client
    )
    backend = LanceDBStore(LanceDBSettings(Path("db")))

    rows = backend.batch_get_by_id("c", [0], VecData)

    assert len(rows) == 1
    assert isinstance(rows[0], VecData)
    assert rows[0].id == 0
    assert rows[0].payload == {"vector": [0.1]}


def test_batch_get_by_id_missing(monkeypatch):
    table = FakeTable()
    client = FakeClient(table)
    monkeypatch.setattr(
        lancedb_mod.lancedb, "connect", lambda path: client
    )
    backend = LanceDBStore(LanceDBSettings(Path("db")))

    with pytest.raises(KeyError):
        backend.batch_get_by_id("c", [9], VecData)


def test_delete(store):
    backend, table = store

    backend.batch_delete_by_id("c", [1, 2])

    assert table.deleted == ["id IN (1, 2)"]


def test_get_by_sim(monkeypatch):
    table = FakeTable(
        rows=[
            {
                "id": 0,
                "payload": json.dumps({"vector": [0.1]}),
                "vector": [0.1],
            }
        ]
    )
    table.search_rows = [
        {
            "id": 0,
            "payload": json.dumps({"vector": [0.1]}),
            "_distance": 0.25,
        }
    ]
    client = FakeClient(table)
    monkeypatch.setattr(
        lancedb_mod.lancedb, "connect", lambda path: client
    )
    backend = LanceDBStore(LanceDBSettings(Path("db")))

    results = backend.get_by_sim("c", [0.1], VecData)

    assert len(results) == 1
    assert isinstance(results[0][0], VecData)
    assert results[0][1] == pytest.approx(0.75)


def test_get_by_hybrid(monkeypatch):
    table = FakeTable(names=("id", "payload", "vector", "text"))
    table.search_rows = [
        {
            "id": 0,
            "payload": json.dumps({"vector": [0.1], "text": "x"}),
            "_relevance_score": 0.5,
        }
    ]
    client = FakeClient(table)
    monkeypatch.setattr(
        lancedb_mod.lancedb, "connect", lambda path: client
    )
    backend = LanceDBStore(LanceDBSettings(Path("db")))

    results = backend.get_by_hybrid(
        "c", "query", [0.1], TextVecData, reranker=object()
    )

    assert len(results) == 1
    assert isinstance(results[0][0], TextVecData)
    assert results[0][1] == 0.5


def test_get_by_hybrid_requires_text_capability(monkeypatch):
    table = FakeTable()
    client = FakeClient(table)
    monkeypatch.setattr(
        lancedb_mod.lancedb, "connect", lambda path: client
    )
    backend = LanceDBStore(LanceDBSettings(Path("db")))

    with pytest.raises(TypeError):
        backend.get_by_hybrid("c", "q", [0.1], VecData)
