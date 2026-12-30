from dataclasses import dataclass

from sgllm.agent import Agent
from sgllm.agent.exts import (
    ContextArgs,
    Invisable,
    Limit,
    get_ctx_args_hooks,
)
from sgllm.agent.loop.hooks import AfterExec, BeforeExec, BeforeLoop
from sgllm.agent.memory import AgentMemory
from sgllm.llm.tool.provider.openai import OpenAIFunction
from sgllm.message import ToolMessage, UserMessage
from tests.agent.helpers import ScriptedLLM, add, prose, tool_calls


# deepcopy 会复制工具实例（包括其成员），因此用模块级列表记录 Hook 的触发
RECORDS: list[str] = []


@dataclass
class CtxTool(OpenAIFunction, ContextArgs):
    # --- Impl ContextArgs --- #

    def read_loop_ctx(self, ctx) -> None:
        RECORDS.append("loop")

    def read_round_ctx(self, ctx) -> None:
        RECORDS.append("round")


@dataclass
class CtxLimitedTool(OpenAIFunction, ContextArgs, Limit):
    limit: int = 0

    # --- Impl Limit --- #

    def set_limit(self, limit: int) -> None:
        self.limit = limit

    def get_limit(self) -> int:
        return self.limit

    # --- Impl ContextArgs --- #

    def read_round_ctx(self, ctx) -> None:
        self.set_limit(1)


@dataclass
class HiddenCtxTool(OpenAIFunction, Invisable, ContextArgs):
    _visable: bool = False

    # --- Impl Invisable --- #

    def set_visable(self, visable: bool) -> None:
        self._visable = visable

    def get_visable(self) -> bool:
        return self._visable

    # --- Impl ContextArgs --- #

    def read_loop_ctx(self, ctx) -> None:
        RECORDS.append("loop")

    def read_round_ctx(self, ctx) -> None:
        RECORDS.append("round")


def make_tool(cls, name: str = "add"):
    return cls.from_callable(add, "add", {"a": "a", "b": "b"}, name)


def test_ctx_args_protocol_isinstance():
    assert isinstance(make_tool(CtxTool), ContextArgs)

    class Plain:
        pass

    assert not isinstance(Plain(), ContextArgs)


def test_get_ctx_args_hooks_configuration():
    hooks = get_ctx_args_hooks()

    assert [type(hook) for hook in hooks] == [BeforeLoop, BeforeExec]


def test_hooks_are_registered_by_default():
    RECORDS.clear()
    llm = ScriptedLLM([prose("done")])
    agent = Agent(AgentMemory.default("system"), llm)
    agent.set_tools([make_tool(CtxTool)])

    agent.invoke(UserMessage("go"))

    # 无工具调用的 Loop 也会触发 BeforeLoop，但不会触发 BeforeExec
    assert RECORDS == ["loop"]


def test_read_loop_once_per_invoke_and_read_round_once_per_round():
    RECORDS.clear()
    llm = ScriptedLLM(
        [
            tool_calls(("a", "add", '{"a": 1, "b": 2}')),
            tool_calls(("b", "add", '{"a": 1, "b": 2}')),
            prose("done"),
        ]
    )
    agent = Agent(AgentMemory.default("system"), llm)
    agent.set_tools([make_tool(CtxTool)])

    agent.invoke(UserMessage("go"))

    assert RECORDS == ["loop", "round", "round"]


def test_read_round_runs_before_limit_refusal():
    RECORDS.clear()
    llm = ScriptedLLM(
        [
            tool_calls(
                ("a", "add", '{"a": 1, "b": 2}'),
                ("b", "add", '{"a": 1, "b": 2}'),
            ),
            prose("done"),
        ]
    )
    tool = make_tool(CtxLimitedTool)
    agent = Agent(AgentMemory.default("system"), llm)
    agent.set_tools([tool])

    agent.invoke(UserMessage("go"))

    # read_round_ctx 每轮把剩余次数重置为 1，因此本轮只拒绝一次调用；
    # 拒绝回执先于实际执行写入 history，故两者的先后不作为断言条件
    receipts = [
        message.content
        for message in agent.get_memory().render()
        if isinstance(message, ToolMessage)
    ]
    assert len(receipts) == 2
    assert "3" in receipts
    assert any("call limit" in receipt for receipt in receipts)


def test_invisible_tool_still_reads_ctx_args():
    RECORDS.clear()
    llm = ScriptedLLM(
        [
            tool_calls(("a", "hidden", '{"a": 1, "b": 2}')),
            prose("done"),
        ]
    )
    agent = Agent(AgentMemory.default("system"), llm)
    agent.set_tools([make_tool(HiddenCtxTool, "hidden")])

    agent.invoke(UserMessage("go"))

    # 工具对模型不可见，但 Loop / Round 级参数仍然写入
    assert RECORDS == ["loop", "round"]
    assert [tool.name for tool in llm.requests[0]["tools"]] == []
