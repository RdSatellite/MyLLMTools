import pytest

from sgllm.agent import Agent
from sgllm.agent.exts import Once, get_once_hooks
from sgllm.agent.loop.hooks import AfterLoop, BeforeLoop
from sgllm.agent.memory import AgentMemory
from tests.agent.helpers import ScriptedLLM, prose
from sgllm.message import UserMessage


class MyOnceAgent(Agent, Once):
    def __init__(self, llm):
        self._done = False
        super().__init__(AgentMemory.default("system"), llm)

    # --- Impl Once --- #

    @property
    def done(self) -> bool:
        return self._done

    def mark_as_done(self) -> None:
        self._done = True


def test_once_protocol_isinstance():
    agent = MyOnceAgent(ScriptedLLM([]))

    assert isinstance(agent, Once)

    class Incomplete:
        @property
        def done(self) -> bool:
            return False

    assert not isinstance(Incomplete(), Once)


def test_get_once_hooks_configuration():
    agent = MyOnceAgent(ScriptedLLM([]))

    hooks = get_once_hooks(agent)

    assert [type(hook) for hook in hooks] == [BeforeLoop, AfterLoop]


def test_once_rejects_second_run_and_writes_receipt():
    agent = MyOnceAgent(
        ScriptedLLM([prose("first"), prose("second")])
    )

    assert agent.invoke(UserMessage("a")) == "first"
    assert agent.done is True

    with pytest.raises(RuntimeError):
        agent.invoke(UserMessage("b"))

    rendered = agent.get_memory().render()
    assert [m.role for m in rendered] == [
        "system",
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert "only run once" in rendered[-1].content
