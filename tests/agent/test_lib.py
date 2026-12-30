from sgllm.agent.lib import (
    DEFAULT_MAX_STEPS,
    Agent,
    _build_hook_manager,
)
from sgllm.agent.loop.hooks import (
    AfterExec,
    BeforeDecide,
    BeforeExec,
    BeforeLoop,
    BeforeRound,
)
from sgllm.agent.memory import AgentMemory
from sgllm.message import UserMessage
from tests.agent.helpers import ScriptedLLM, make_add_tool, prose


def test_default_construction():
    llm = ScriptedLLM([prose()])
    agent = Agent.default(llm)

    assert agent.llm is llm
    assert isinstance(agent.get_memory(), AgentMemory)
    assert agent.tools == []
    assert agent.max_steps == DEFAULT_MAX_STEPS


def test_set_tools():
    llm = ScriptedLLM([prose()])
    agent = Agent.default(llm)
    tool = make_add_tool(llm)

    agent.set_tools([tool])

    assert agent.tools == [tool]


def test_forget_all_clears_work_memory():
    agent = Agent.default(ScriptedLLM([prose()]))
    agent.get_memory().append([UserMessage("hi")])

    agent.forget_all()

    rendered = agent.get_memory().render()
    assert len(rendered) == 1
    assert rendered[0].role == "system"


def test_invoke_simple_answer():
    agent = Agent.default(ScriptedLLM([prose("hello")]))

    assert agent.invoke(UserMessage("hi")) == "hello"

    rendered = agent.get_memory().render()
    assert [m.role for m in rendered] == ["system", "user", "assistant"]


def test_invoke_uses_tool_copy():
    llm = ScriptedLLM([prose()])
    agent = Agent.default(llm)
    tool = make_add_tool(llm)
    agent.set_tools([tool])

    seen = {}

    def capture(ctx):
        seen["ctx_tools"] = ctx.tools

    from sgllm.agent.loop.hooks import BeforeLoop

    agent.hook_manager.register(BeforeLoop(capture))
    agent.invoke(UserMessage("hi"))

    assert seen["ctx_tools"] is not agent.tools
    assert seen["ctx_tools"][0] is not agent.tools[0]


def test_hook_manager_registration_counts():
    llm = ScriptedLLM([prose()])
    agent = Agent.default(llm)

    manager = _build_hook_manager(agent, [BeforeLoop(lambda ctx: None)])

    assert len(manager._hooks[BeforeRound]) == 2   # MemorySync.init_ctx + cancel
    assert len(manager._hooks[BeforeDecide]) == 3  # reset_cursor + cancel + invisible
    assert len(manager._hooks[BeforeExec]) == 4    # reset_cursor + ctx_args + limit + cancel
    assert len(manager._hooks[AfterExec]) == 2     # sync + limit
    assert len(manager._hooks[BeforeLoop]) == 2    # ctx_args + user hook
