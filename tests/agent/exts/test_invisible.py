from dataclasses import dataclass

from sgllm.agent import Agent
from sgllm.agent.exts import Invisable, get_invisible_hooks
from sgllm.agent.loop.hooks import AfterDecide, BeforeDecide
from sgllm.agent.memory import AgentMemory
from sgllm.llm.tool.provider.openai import OpenAIFunction
from sgllm.message import ToolMessage, UserMessage
from tests.agent.helpers import ScriptedLLM, add, prose, tool_calls


@dataclass
class InvisableTool(OpenAIFunction, Invisable):
    _visable: bool = True

    # --- Impl Invisable --- #

    def set_visable(self, visable: bool) -> None:
        self._visable = visable

    def get_visable(self) -> bool:
        return self._visable


def make_invisable_tool(name: str = "add") -> InvisableTool:
    return InvisableTool.from_callable(
        add, "add", {"a": "a", "b": "b"}, name
    )


def test_invisable_protocol_isinstance():
    tool = make_invisable_tool()

    assert isinstance(tool, Invisable)

    class Plain:
        pass

    assert not isinstance(Plain(), Invisable)


def test_visable_property_is_sugar_for_get_visable():
    tool = make_invisable_tool()

    assert tool.visable is True
    assert tool.visable is tool.get_visable()

    tool.set_visable(False)

    assert tool.visable is False
    assert tool.visable is tool.get_visable()


def test_get_invisible_hooks_configuration():
    hooks = get_invisible_hooks()

    assert [type(hook) for hook in hooks] == [BeforeDecide, AfterDecide]


def test_invisible_tool_is_hidden_from_model_but_still_callable():
    llm = ScriptedLLM(
        [
            tool_calls(("a", "hidden", '{"a": 1, "b": 2}')),
            prose("done"),
        ]
    )
    shown = make_invisable_tool("shown")
    hidden = make_invisable_tool("hidden")
    hidden.set_visable(False)

    agent = Agent(AgentMemory.default("system"), llm)
    agent.set_tools([shown, hidden])

    assert agent.invoke(UserMessage("go")) == "done"

    # 模型本轮只看到可见的工具
    assert [tool.name for tool in llm.requests[0]["tools"]] == ["shown"]

    # 不可见的工具仍然可以按名调用
    receipts = [
        message
        for message in agent.get_memory().render()
        if isinstance(message, ToolMessage)
    ]
    assert [message.content for message in receipts] == ["3"]

    # Agent 持有的原件不受运行期可见性影响
    assert agent.tools[1].visable is False
