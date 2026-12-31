from types import SimpleNamespace

from pydantic import BaseModel

from sgllm.llm.provider.codex import client as codex_client
from sgllm.llm.provider.codex import CodexLLM
from sgllm.message import SystemMessage, UserMessage


class Answer(BaseModel):
    summary: str
    score: int


class FakeThread:
    def __init__(self, parent: "FakeCodex"):
        self.parent = parent

    def run(self, prompt, **kwargs):
        self.parent.calls.append((prompt, kwargs))
        return SimpleNamespace(final_response=self.parent.response)


class FakeCodex:
    instances: list["FakeCodex"] = []

    def __init__(self, config=None):
        self.config = config
        self.response = "hello"
        self.calls = []
        self.started_threads = []
        self.closed = False
        FakeCodex.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.closed = True

    def thread_start(self, **kwargs):
        self.started_threads.append(kwargs)
        return FakeThread(self)


def install_fake(monkeypatch, response: str = "hello"):
    FakeCodex.instances = []
    made = []

    def factory(config=None):
        codex = FakeCodex(config=config)
        codex.response = response
        made.append(codex)
        return codex

    monkeypatch.setattr(codex_client, "Codex", factory)
    return made


def test_render_messages():
    text = CodexLLM.render_messages([
        SystemMessage("sys"),
        UserMessage("hi"),
    ])

    assert text == "[system]\nsys\n\n[user]\nhi"


def test_send_calls_codex_and_closes(monkeypatch):
    install_fake(monkeypatch)
    llm = CodexLLM(config="cfg")

    reply = llm.send({"messages": [UserMessage("hi")]})

    assert reply == "hello"
    codex = FakeCodex.instances[0]
    assert codex.config == "cfg"
    assert codex.closed is True
    assert codex.started_threads == [{"ephemeral": True, "sandbox": codex_client._SANDBOX}]
    assert codex.calls == [("[user]\nhi", {})]


def test_send_passes_kwargs(monkeypatch):
    install_fake(monkeypatch)
    llm = CodexLLM()

    llm.send({"messages": [UserMessage("hi")]}, model="m", effort="low")

    assert FakeCodex.instances[0].calls == [("[user]\nhi", {"model": "m", "effort": "low"})]


def test_send_empty_response(monkeypatch):
    install_fake(monkeypatch, response=None)
    llm = CodexLLM()

    assert llm.send({"messages": [UserMessage("hi")]}) == ""


def test_send_structured_sets_output_schema(monkeypatch):
    install_fake(monkeypatch, response='{"summary": "ok", "score": 9}')
    llm = CodexLLM()

    answer = llm.send_structured({
        "messages": [UserMessage("rate it")],
        "schema": Answer,
    })

    assert answer == Answer(summary="ok", score=9)
    prompt, kwargs = FakeCodex.instances[0].calls[0]
    assert kwargs["output_schema"] == codex_client._normalize_strict(
        Answer.model_json_schema()
    )
    assert prompt == "[user]\nrate it"


def test_normalize_strict_nested():
    class Inner(BaseModel):
        name: str
        note: str | None = None

    class Outer(BaseModel):
        inner: Inner
        tags: list[str]

    schema = codex_client._normalize_strict(Outer.model_json_schema())

    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == {"inner", "tags"}
    inner = schema["$defs"]["Inner"]
    assert inner["additionalProperties"] is False
    assert set(inner["required"]) == {"name", "note"}


def test_send_structured_argument_invalid(monkeypatch):
    install_fake(monkeypatch, response='{"summary": "ok"}')
    llm = CodexLLM()

    try:
        llm.send_structured({
            "messages": [UserMessage("rate it")],
            "schema": Answer,
        })
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")
