"""仅测试使用的知识 MCP Server：生产的工具定义和检索流程，替换掉知识库与模型。

特殊查询用来制造故障：__exit__ 让进程退出，__sleep__ 拖慢响应，__error__ 让检索失败，
__env__ 报告环境变量是否可见，__pid__ 返回 server 进程号。
"""
import asyncio
import json
import os
import re
from pathlib import Path
from types import SimpleNamespace

from mcp_servers.knowledge import serve
from tooling.hybrid_retrieval import BM25Index
from tooling.knowledge_service import KnowledgeService


class TestKnowledge:
    def __init__(self):
        self.documents = []

    async def doc_count_async(self):
        return len(self.documents)

    async def add_documents_async(self, documents):
        self.documents.extend({**doc, "chunk_id": f"uploaded:{i}", "chunk": 0}
                              for i, doc in enumerate(documents, start=len(self.documents)))
        return len(documents)

    async def search_bm25_async(self, query, top_k):
        return BM25Index(self.documents).search(query, top_k)

    async def search_async(self, query, top_k):
        if query == "__exit__":
            os._exit(73)
        if query == "__sleep__":
            await asyncio.sleep(2)
        if query == "__error__":
            raise RuntimeError("测试后端异常")
        if query == "__env__":
            return [{"chunk_id": "env", **{key: key in os.environ for key in (
                "ANTHROPIC_API_KEY", "REDIS_PASSWORD", "REDIS_URL")}}]
        if query == "__pid__":
            return [{"chunk_id": "pid", "pid": os.getpid()}]
        return [{"chunk_id": f"vector:{query}", "title": "演示知识", "content": query}, *self.documents][:top_k]


class TestModel:
    def __init__(self, log_dir):
        self.messages = self
        self.log_dir = log_dir

    async def create(self, **kwargs):
        prompt = kwargs["messages"][0]["content"]
        stage = "rewrite" if prompt.startswith("将以下用户查询") else "rerank"
        with (self.log_dir / "fixture-model.jsonl").open("a") as stream:
            stream.write(json.dumps({"stage": stage, "pid": os.getpid()}) + "\n")
        default = "[]" if stage == "rewrite" else json.dumps(list(range(len(re.findall(r"^\d+\. ", prompt, re.M)))))
        text = os.getenv("FIXTURE_REWRITES" if stage == "rewrite" else "FIXTURE_RANK", default)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], stop_reason="end_turn")

    async def close(self):
        pass


if __name__ == "__main__":
    model = TestModel(Path(os.environ["FIXTURE_LOG_DIR"]))
    asyncio.run(serve(KnowledgeService({"api_key": "test", "model": "test"}, client=model, knowledge=TestKnowledge())))
