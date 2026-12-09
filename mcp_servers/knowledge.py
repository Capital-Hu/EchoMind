"""知识 MCP Server：知识库检索（查询改写 + 向量/BM25 混合召回 + 重排）与知识导入。

知识是公开资料，工具不需要调用身份。检索过程的诊断信息（各路召回、是否重排）放在结果 _meta 中，
模型只看到检索结果本身。
"""
import asyncio
import logging
import os
from typing import Annotated, List

from mcp.server.fastmcp import FastMCP
from mcp.types import CallToolResult, TextContent, ToolAnnotations
from pydantic import BaseModel, Field

from mcp_servers.common import result
from tooling.knowledge_service import KnowledgeService

READ = ToolAnnotations(readOnlyHint=True, idempotentHint=True, openWorldHint=False)


class Document(BaseModel):
    title: Annotated[str, Field(max_length=500)]
    content: Annotated[str, Field(min_length=1, max_length=50000)]


def build_server(service: KnowledgeService) -> FastMCP:
    server = FastMCP("echomind-knowledge", log_level="WARNING")

    @server.tool(annotations=READ)
    async def search(query: Annotated[str, Field(min_length=1, max_length=2000, pattern=r"\S")],
                     top_k: Annotated[int, Field(ge=1, le=8)] = 5) -> CallToolResult:
        """搜索平台知识库，核实政策、业务规则和办理要求。返回文档标题、正文和相关度；不能查询用户订单或执行退款。"""
        found = await service.search_with_rewrite(query, top_k)
        meta = {"echomind/search": {"reranked": found.reranked, "retrievals": found.retrievals}}
        if not found.success:
            return CallToolResult(content=[TextContent(type="text", text=found.error)], isError=True, _meta=meta)
        return result({"results": found.data}, meta)

    @server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False,
                                             openWorldHint=False))
    async def add_documents(documents: Annotated[List[Document], Field(min_length=1, max_length=100)]) -> CallToolResult:
        """知识管理接口使用：向知识库导入文档。"""
        return result(await service.add_documents([doc.model_dump() for doc in documents]))

    @server.tool(annotations=READ)
    async def stats() -> CallToolResult:
        """知识管理接口使用：读取知识库文档片段数量。"""
        return result(await service.stats())

    return server


def model_config():
    config = {"api_key": os.environ["ANTHROPIC_API_KEY"], "model": os.environ["ANTHROPIC_MODEL"]}
    if os.getenv("ANTHROPIC_BASE_URL"):
        config["base_url"] = os.environ["ANTHROPIC_BASE_URL"]
    return config


async def serve(service: KnowledgeService):
    try:
        await build_server(service).run_stdio_async()
    finally:
        await service.close()


if __name__ == "__main__":
    logging.basicConfig(level=os.getenv("LOG_LEVEL") or "INFO",
                        format="%(asctime)s mcp-knowledge %(levelname)s %(message)s")
    asyncio.run(serve(KnowledgeService(model_config())))
