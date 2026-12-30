from dataclasses import dataclass

from sgllm.agent import Agent
from sgllm.agent.exts import Limit, get_limit_hooks
from sgllm.agent.loop.hooks import AfterExec, BeforeExec
from sgllm.agent.memory import AgentMemory
from sgllm.llm.tool.provider.openai import OpenAIFunction
from sgllm.message import ToolMessage, UserMessage
from tests.agent.helpers import ScriptedLLM, add, prose, tool_calls


@dataclass
class LimitedTool(OpenAIFunction, Limit):
    limit: int = 0

    # --- Impl Limit --- #

    def set_limit(self, limit: int) -> None:
        self.limit = limit

    def get_limit(self) -> int:
        return self.limit


def test_limit_protocol_isinstance():
    tool = LimitedTool.from_callable(
        add, "add", {"a": "a", "b": "b"}, "add"
    )

    assert isinstance(tool, Limit)

    class Plain:
        pass

    assert not isinstance(Plain(), Limit)


def test_get_limit_hooks_configuration():
    hooks = get_limit_hooks()

    assert [type(hook) for hook in hooks] == [BeforeExec, AfterExec]


def test_limit_end_to_end():
    llm = ScriptedLLM(
        [
            tool_calls(
                ("a", "add", '{"a": 1, "b": 2}'),
                ("b", "add", '{"a": 1, "b": 2}'),
                ("c", "add", '{"a": 1, "b": 2}'),
            ),
            prose("done"),
        ]
    )
    tool = LimitedTool.from_callable(
        add, "add", {"a": "a", "b": "b"}, "add"
    )
    tool.set_limit(1)

    agent = Agent(AgentMemory.default("system"), llm)
    agent.set_tools([tool])

    assert agent.invoke(UserMessage("go")) == "done"

    rendered = agent.get_memory().render()
    receipts = [m for m in rendered if isinstance(m, ToolMessage)]
    errors = [m for m in receipts if m.content.startswith("Error:")]
    successes = [m for m in receipts if m.content == "3"]

    assert len(errors) == 2
    assert len(successes) == 1
    assert all("call limit" in m.content for m in errors)

    # Agent 持有的原件不受运行期扣减影响
    assert agent.tools[0].get_limit() == 1
