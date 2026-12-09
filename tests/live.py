"""真实模型 API 测试的公共夹具：从 .env 读取凭证，记录每次真实请求，启动真实 MCP 子进程。"""
import asyncio
import copy
import os
import unittest
from contextlib import AsyncExitStack
from datetime import datetime, timezone
from pathlib import Path

from anthropic import AsyncAnthropic
from dotenv import dotenv_values

from agents.hooks import confirm_return_submit
from agents.permissions import ECHOMIND_PERMISSIONS
from agents.roles import DEMO_POLICY
from agents.runtime import AgentRuntime
from core.skill_loader import SkillManager
from tests.servers import business_server, python_server, start_manager
from tooling.tool_manager import ToolManager

ROOT = Path(__file__).resolve().parent.parent


def live_config():
    """以项目 .env 为准（shell 中可能残留其他服务的 ANTHROPIC_* 变量），缺失项再读环境变量。"""
    env = {**os.environ, **{k: v for k, v in dotenv_values(ROOT / ".env").items() if v}}
    key, model = env.get("ANTHROPIC_API_KEY"), env.get("ANTHROPIC_MODEL")
    if not key or not model:
        raise unittest.SkipTest("需要在 .env 中配置 ANTHROPIC_API_KEY 和 ANTHROPIC_MODEL")
    config = {"api_key": key, "model": model}
    if env.get("ANTHROPIC_BASE_URL"):
        config["base_url"] = env["ANTHROPIC_BASE_URL"]
    return config


class RecordingClient:
    """真实 AsyncAnthropic 的薄包装：请求原样发出，同时记录请求参数和时间，用于断言。"""

    def __init__(self, config):
        self._client = AsyncAnthropic(**{k: v for k, v in config.items() if k != "model"}, max_retries=2, timeout=120)
        self.messages = self
        self.requests = []

    async def create(self, **kwargs):
        loop = asyncio.get_running_loop()
        record = {"kwargs": copy.deepcopy(kwargs), "started": loop.time()}
        self.requests.append(record)
        response = await self._client.messages.create(**kwargs)
        record["ended"] = loop.time()
        return response

    def stream(self, **kwargs):
        record = {"kwargs": copy.deepcopy(kwargs), "stream": True}
        self.requests.append(record)
        return _RecordedStream(self._client.messages.stream(**kwargs), record)

    def by_system_prefix(self, prefix):
        return [r for r in self.requests if str(r["kwargs"].get("system", "")).startswith(prefix)]

    async def close(self):
        await self._client.close()


class _RecordedStream:
    def __init__(self, manager, record):
        self._manager, self._record = manager, record

    async def __aenter__(self):
        self._record["started"] = asyncio.get_running_loop().time()
        return await self._manager.__aenter__()

    async def __aexit__(self, *exc):
        self._record["ended"] = asyncio.get_running_loop().time()
        return await self._manager.__aexit__(*exc)


async def start_tools(stack: AsyncExitStack, directory: Path, config) -> ToolManager:
    knowledge = python_server("knowledge", "tests.agent_knowledge_server", {
        "ANTHROPIC_API_KEY": config["api_key"], "ANTHROPIC_MODEL": config["model"],
        "ANTHROPIC_BASE_URL": config.get("base_url", ""), "CLAUDE_MAX_TOKENS": os.getenv("CLAUDE_MAX_TOKENS", "4096")})
    manager = await start_manager(directory, knowledge, business_server(directory), startup_timeout=30)
    stack.push_async_callback(manager.close)
    return manager


def make_runtime(client, config, manager, *, skills=True, budget=24) -> AgentRuntime:
    skill_manager = None
    if skills:
        skill_manager = SkillManager(str(ROOT / "skills"))
        skill_manager.load()
    return AgentRuntime(client, config["model"], manager, permissions=ECHOMIND_PERMISSIONS, policy=DEMO_POLICY,
                        skills=skill_manager, hooks=[confirm_return_submit(manager)],
                        turn_llm_budget=budget, clock=lambda: datetime.now(timezone.utc))
