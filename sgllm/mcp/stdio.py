# stdio.py (mcp.stdio) 以 stdio 传输形式启动 MCP Server

import anyio
from mcp.server.stdio import stdio_server

from .server import Tools, build_server


async def _serve(server, ) -> None:
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            server.create_initialization_options(),
        )


def run_stdio(tools: Tools, name: str = "sgllm") -> None:
    """
    以 stdio 传输运行 MCP Server，阻塞直到 stdin 关闭

    WARNING: stdout 专用，工具内部不要向 stdout 打印内容
    """
    anyio.run(_serve, build_server(tools, name))
