from sgllm.agent import Agent, BaseAgent
from sgllm.message import BaseMessage
from tests.agent.helpers import ScriptedLLM, prose


class FakeAgent:
    def __init__(self):
        self.llm = ScriptedLLM([prose()])
        self.tools = []
        self.max_steps = 8

    def invoke(self, msg: BaseMessage) -> str:
        return str(msg)

    def set_tools(self, tools) -> None:
        self.tools = tools

    def forget_all(self) -> None:
        self.tools = []

    def get_memory(self):
        return None


def test_agent_implements_base_agent():
    agent = Agent.default(ScriptedLLM([prose()]))

    assert isinstance(agent, BaseAgent)


def test_structural_base_agent():
    assert isinstance(FakeAgent(), BaseAgent)


def test_incomplete_agent_is_rejected():
    class Incomplete:
        llm = None

    assert not isinstance(Incomplete(), BaseAgent)
