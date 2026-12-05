"""Agent 测试用的 MCP 服务：生产协议、真实业务 SQLite、真实模型改写与重排。

与生产唯一的区别是知识库：用内存 BM25 代替 ChromaDB 向量库（测试环境不启动 Chroma），
并预置几篇演示政策文档。
"""
import asyncio
import json
import os
from pathlib import Path

from mcp.server.stdio import stdio_server

from tooling.business_store import BusinessStore
from tooling.hybrid_retrieval import BM25Index
from tooling.knowledge_service import KnowledgeService
from tooling.mcp_server import build_server

ROOT = Path(__file__).resolve().parent.parent
POLICY_DOCS = [
    {"title": "退货政策", "content": "已签收商品在购买后 7 天内可申请自助退货，需说明退货原因。"
                                    "退货申请提交后由仓库验收，验收通过后按订单实付金额原路退款，通常 3-7 个工作日到账。"
                                    "超过 7 天、商品存在质量争议或需要部分退款的，需要人工客服处理。"},
    {"title": "物流配送说明", "content": "订单发货后通常 2-4 天送达。已发货但未签收的订单不能申请退货，可在签收后再办理。"},
    {"title": "登录问题排查", "content": "无法登录时：先确认账号和密码输入正确，再尝试重置密码；"
                                      "提示 401 通常是登录状态过期，退出后重新登录即可；连续失败 5 次账号会锁定 30 分钟。"},
]


class MemoryKnowledge:
    def __init__(self):
        sample = json.loads((ROOT / "fixtures/knowledge/sample_knowledge.json").read_text(encoding="utf-8"))
        self.documents = [{**doc, "chunk_id": f"seed:{i}", "chunk": 0}
                          for i, doc in enumerate(POLICY_DOCS + sample)]

    async def doc_count_async(self):
        return len(self.documents)

    async def add_documents_async(self, documents):
        start = len(self.documents)
        self.documents.extend({**doc, "chunk_id": f"uploaded:{start + i}", "chunk": 0} for i, doc in enumerate(documents))
        return len(documents)

    async def search_async(self, query, top_k):
        return BM25Index(self.documents).search(query, top_k)

    async def search_bm25_async(self, query, top_k):
        return BM25Index(self.documents).search(query, top_k)


async def main():
    config = {"api_key": os.environ["ANTHROPIC_API_KEY"], "model": os.environ["ANTHROPIC_MODEL"]}
    if os.getenv("ANTHROPIC_BASE_URL"):
        config["base_url"] = os.environ["ANTHROPIC_BASE_URL"]
    service = KnowledgeService(config, knowledge=MemoryKnowledge())
    business = BusinessStore(os.environ["BUSINESS_DB_PATH"])
    server = build_server(service, business, os.environ["ECHOMIND_MCP_TOKEN"], os.environ["ECHOMIND_MCP_AUDIT_PATH"])
    try:
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())
    finally:
        await service.close()


if __name__ == "__main__":
    asyncio.run(main())
