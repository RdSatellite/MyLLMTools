from sgllm.store import KvStore


class FakeKvStore(KvStore):
    def __init__(self):
        self.items = {}
        self.calls = []

    def batch_set(self, collection_name, data):
        self.calls.append(("set", collection_name, list(data)))
        ids = []
        for item in data:
            item_id = len(self.items)
            self.items[item_id] = item
            ids.append(item_id)
        return ids

    def batch_get_by_id(self, collection_name, ids, data_cls):
        self.calls.append(("get", collection_name, list(ids)))
        return [self.items[i] for i in ids]

    def batch_delete_by_id(self, collection_name, ids):
        self.calls.append(("delete", collection_name, list(ids)))
        for i in ids:
            self.items.pop(i)


def test_set_delegates_to_batch_set():
    store = FakeKvStore()

    assert store.set("c", "item") == 0
    assert store.calls == [("set", "c", ["item"])]


def test_get_by_id_delegates_to_batch_get():
    store = FakeKvStore()
    store.set("c", "item")

    assert store.get_by_id("c", 0, object) == "item"
    assert store.calls[-1] == ("get", "c", [0])


def test_delete_by_id_delegates_to_batch_delete():
    store = FakeKvStore()
    store.set("c", "item")

    store.delete_by_id("c", 0)

    assert store.calls[-1] == ("delete", "c", [0])
    assert store.items == {}
