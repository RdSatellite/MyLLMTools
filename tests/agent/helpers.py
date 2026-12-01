from sgllm.agent.tool import make_tool
from sgllm.llm.tool import ToolCallDecision
from sgllm.llm.tool.provider.openai import OpenAIFunction, OpenAIToolCall


class ScriptedLLM:
    """按脚本依次返回 decision 的 ToolCallLLM，用于测试。"""

    def __init__(self, decisions: list[ToolCallDecision]):
        self.decisions = list(decisions)
        self.requests = []

    @classmethod
    def tool_type(cls) -> type[OpenAIFunction]:
        return OpenAIFunction

    @classmethod
    def call_type(cls) -> type[OpenAIToolCall]:
        return OpenAIToolCall

    def decide_callings(self, req):
        self.requests.append(req)
        return self.decisions.pop(0)


def prose(text: str = "ok") -> ToolCallDecision:
    return ToolCallDecision(content=text, finish_reason="stop", calls=[])


def tool_calls(*specs: tuple[str, str, str]) -> ToolCallDecision:
    calls = [OpenAIToolCall(call_id, name, args) for call_id, name, args in specs]
    return ToolCallDecision(content="", finish_reason="tool_calls", calls=calls)


def add(a: int, b: int) -> int:
    return a + b


def make_add_tool(llm, name: str = "add"):
    return make_tool(llm, add, "add", {"a": "a", "b": "b"}, name)
