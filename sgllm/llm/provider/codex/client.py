# client.py (codex.client) 提供基于 Codex 的 StructuredLLM 实现

# NOTE: Codex 本身即具备运行环境的 Agent Runtime，而非原生 LLM 接口
# NOTE: 将其作为普通 LLM Client 使用为退化！你需要理解自己为何使用此实现

from typing import Any

from openai_codex import Codex, CodexConfig, Sandbox
from pydantic import BaseModel

from ...base import BaseReq
from ...structured.helper import Helper
from ...structured.lib import StructuredLLM, StructuredReq
from sgllm.message import BaseMessage


# 此用法限定沙箱只读，需要应用 Codex Runtime 能力修改本机文件请直接构造 Codex 实例
_SANDBOX = Sandbox.read_only


def _normalize_strict(schema: dict[str, Any]) -> dict[str, Any]:
    """
    将 Pydantic 生成的 JSON Schema 递归调整为 strict 模式要求。

    Codex 的 output_schema 以 strict 模式发送，要求所有 object 都声明
    `additionalProperties: false` 且把所有 properties 列进 `required`。
    """
    has_props = isinstance(schema.get("properties"), dict)
    result: dict[str, Any] = {}
    for key, value in schema.items():
        if key in ("required", "additionalProperties") and has_props:
            continue
        if key == "properties" and isinstance(value, dict):
            result[key] = {
                name: _normalize_strict(prop) if isinstance(prop, dict) else prop
                for name, prop in value.items()
            }
        elif key in ("$defs", "definitions") and isinstance(value, dict):
            result[key] = {
                name: _normalize_strict(sub) if isinstance(sub, dict) else sub
                for name, sub in value.items()
            }
        elif key == "items" and isinstance(value, dict):
            result[key] = _normalize_strict(value)
        elif key in ("anyOf", "oneOf", "allOf") and isinstance(value, list):
            result[key] = [
                _normalize_strict(sub) if isinstance(sub, dict) else sub
                for sub in value
            ]
        else:
            result[key] = value
    if has_props:
        result["required"] = list(schema["properties"].keys())
        result["additionalProperties"] = False
    return result


class CodexLLM(StructuredLLM):
    """基于本机 Codex runtime 的 LLM 实现"""

    def __init__(self, config: CodexConfig | None = None) -> None:
        self.config = config

    @staticmethod
    def render_messages(msgs: list[BaseMessage]) -> str:
        """
        将历史消息渲染为 str 文本
        
        Codex Runtime 不同于 Api 调用，原生只接受 str 输入
        
        Args:
            msgs: 历史消息列表
        """
        return "\n\n".join(
            f"[{m.to_dict()['role']}]\n{m.to_dict()['content'] or ''}"
            for m in msgs
        )

    # --- Impl BaseLLM --- #

    def send(self, req: BaseReq, **kwargs: Any) -> str:
        prompt = self.render_messages(req["messages"])

        with Codex(self.config) as codex:
            thread = codex.thread_start(
                ephemeral=True,
                sandbox=_SANDBOX,
            )
            result = thread.run(prompt, **kwargs)

        return result.final_response or ""

    # --- Impl StructuredLLM --- #

    def send_structured[T: BaseModel](
        self,
        req: StructuredReq[T],
        **kwargs: Any,
    ) -> T:
        """Codex SDK 所支持的原生 StructuredOutput 接入"""

        schema = req["schema"]
        kwargs.setdefault(
            "output_schema",
            _normalize_strict(schema.model_json_schema()),
        )

        raw = self.send(req, **kwargs)

        return Helper.parse(raw, schema)


# NOTE: 本地 Codex SDK 不对 ToolCall 的原生实现要件提供支持
# NOTE: 即 decide_calling 等无法获得原生支持
# NOTE: 考虑到 Codex 本身即 Agent Runtime，可以直接通过 MCP 扩展
# NOTE: 若依然使用 sgllm 提供支持，sgllm.mcp 提供将 Function 转换为 MCP 暴露给 Codex Runtime 的简易支持
