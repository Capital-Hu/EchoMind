"""τ² 原版 Retail 环境包装成一个标准 MCP Server。

τ² 的工具是运行时生成的（名字和参数来自官方 openai_schema），所以这里用 SDK 的底层 Server 手写
tools/list 与 tools/call，而不是 FastMCP 的装饰器。τ² 自带的 READ/WRITE 标注转换成 readOnlyHint。
"""
import asyncio
import os
import uuid
from pathlib import Path

import mcp.types as types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
from tau2.data_model.message import AssistantMessage, ToolCall
from tau2.domains.retail.environment import get_environment
from tau2.environment.toolkit import ToolType


HANDOFF_TOOL = 'transfer_to_human_agents'


def read_only(environment, name):
    return name != HANDOFF_TOOL and environment.tools.tool_type(name) != ToolType.WRITE


class Retail:
    def __init__(self, directory):
        self.environment = get_environment()
        self.directory = Path(directory)
        (self.directory / 'tools.jsonl').touch()
        self.save('before.json')

    def save(self, name):
        (self.directory / name).write_text(self.environment.tools.db.model_dump_json(indent=2))

    def call(self, name, arguments):
        call = ToolCall(id=uuid.uuid4().hex, name=name, arguments=arguments)
        response = self.environment.get_response(call)
        with (self.directory / 'tools.jsonl').open('a') as stream:
            stream.write(AssistantMessage(role='assistant', tool_calls=[call]).model_dump_json() + '\n')
            stream.write(response.model_dump_json() + '\n')
        self.save('after.json')
        if response.error:
            raise ValueError(response.content)
        return response.content


def build_server(retail):
    server = Server('tau2-retail')
    tools = [types.Tool(name=tool.name, description=tool.openai_schema['function']['description'],
                        inputSchema=tool.openai_schema['function']['parameters'],
                        annotations=types.ToolAnnotations(readOnlyHint=read_only(retail.environment, tool.name)))
             for tool in retail.environment.get_tools()]

    @server.list_tools()
    async def list_tools():
        return tools

    @server.call_tool()
    async def call_tool(name, arguments):
        # 抛出的异常由 SDK 转成 isError 结果，原文就是 τ² 返回的错误信息。
        return [types.TextContent(type='text', text=retail.call(name, arguments))]

    return server


async def main():
    retail = Retail(os.environ['ECHOMIND_EVAL_DIR'])
    retail.save('after.json')
    server = build_server(retail)
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


if __name__ == '__main__':
    asyncio.run(main())
