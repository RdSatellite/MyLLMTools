# server.py (mcp.server) 将 sgllm 的 Function 工具集转换并暴露为 MCP Server

from typing import Any

from mcp import types
from mcp.server.lowlevel import Server

from sgllm.llm.tool.entity import Function, Parameters
from sgllm.llm.tool.error import ToolCallError


type Tools = list[Function[Any]]


def function_to_tool(fn: Function) -> types.Tool:
    """将 Function 实体转换为 MCP Tool"""
    params: Parameters = fn.parameters
    schema = {
        "type": "object",
        "properties": {
            name: {"type": prop.type, "description": prop.description}
            for name, prop in params.properties.items()
        },
        "required": list(params.required),
    }
    return types.Tool(
        name=fn.name,
        description=fn.description,
        inputSchema=schema,
    )


def _error_result(text: str) -> types.CallToolResult:
    """封装错误信息"""
    return types.CallToolResult(
        content=[types.TextContent(text=text)],
        isError=True,
    )


def build_server(tools: Tools, name: str = "sgllm") -> Server:
    """由 Funtion 工具集构造 MCP Server"""
    by_name = {tool.name: tool for tool in tools}

    async def list_tools(
        ctx: Any,
        params: Any,
    ) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[function_to_tool(t) for t in tools])

    async def call_tool(
        ctx: Any,
        params: types.CallToolRequestParams,
    ) -> types.CallToolResult:
        tool = by_name.get(params.name)
        if tool is None:
            return _error_result(f"Error: unknown tool {params.name!r}")

        args = params.arguments or {}
        try:
            result = tool(args)
            content = tool.content_of(result)
        except ToolCallError as exc:
            return _error_result(f"Error: {exc}")
        except Exception as exc:
            return _error_result(
                f"Error: the tool raised {type(exc).__name__}: {exc}"
            )

        return types.CallToolResult(content=[types.TextContent(text=content)])
    
    return Server(
        name=name,
        on_list_tools=list_tools,
        on_call_tool=call_tool,
    )

