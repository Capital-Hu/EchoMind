"""Construct an isolated instance of the normal HTTP chat path."""
import asyncio
import os
import socket
import sys
from contextlib import AsyncExitStack, asynccontextmanager

import uvicorn
import httpx
from anthropic import AsyncAnthropic

from agents.chat_workflow import ChatWorkflow
from agents.permissions import Permissions
from agents.runtime import AgentRuntime
from tau2.domains.retail.environment import get_environment
from evaluation.retail import HANDOFF_TOOL, read_only
from evaluation.chroma import connect, database_name
from evaluation.meter import MeteredClient
from memory.conversation_memory import MemoryManager
from tooling.mcp_host import MCPHost, ServerConfig
from tooling.tool_manager import ToolManager

SERVER = "retail"


def permissions(environment):
    """按 τ² 自身的 READ/WRITE 标注分配：查询给只读子 Agent，写操作只给前台并强制审核，转人工只给前台。"""
    names = [tool.name for tool in environment.get_tools()]
    reads = tuple(f"mcp__{SERVER}__{name}" for name in names if read_only(environment, name))
    writes = tuple(f"mcp__{SERVER}__{name}" for name in names
                   if not read_only(environment, name) and name != HANDOFF_TOOL)
    return Permissions(tools={"concierge": (*writes, f"mcp__{SERVER}__{HANDOFF_TOOL}"),
                              "investigator": reads, "reviewer": reads}, review=writes)

@asynccontextmanager
async def runtime(directory, call_limit):
    import api.main as api
    cfg = api._anthropic_cfg()
    client_cfg = {k: v for k, v in cfg.items() if k != "model"}
    client_cfg.update(max_retries=0, timeout=90)
    async with AsyncExitStack() as stack:
        client = MeteredClient(AsyncAnthropic(**client_cfg), directory / "usage.sqlite3", "system", call_limit)
        stack.push_async_callback(client.close)
        environment = get_environment()
        database = database_name(directory)
        chroma = await asyncio.to_thread(connect, database, create=True)
        prefix = f"eval:{directory.parent.name}:{directory.name}:"
        memory = MemoryManager(redis_url=os.environ["ECHOMIND_EVAL_REDIS_URL"],
                               chroma_path=str(directory / "memory"), chroma_client=chroma,
                               key_prefix=prefix, **cfg)
        stack.push_async_callback(memory.close)
        await memory._client.close()
        memory._client = client
        memory.problem_records._client = client
        await memory._redis.ping()
        server = ServerConfig(SERVER, sys.executable, ("-m", "evaluation.retail"),
                              {"ECHOMIND_EVAL_DIR": str(directory), "TAU2_DATA_DIR": os.environ["TAU2_DATA_DIR"]})
        manager = ToolManager(MCPHost({SERVER: server}, log_dir=directory), settings={})
        stack.push_async_callback(manager.close)
        await manager.start()
        # τ² 没有知识库工具，researcher 不会被提供；业务规则使用官方 policy，不加载 Skills。
        agents = AgentRuntime(client, cfg["model"], manager, permissions=permissions(environment),
                              policy=environment.policy, handoff_tools=(f"mcp__{SERVER}__{HANDOFF_TOOL}",))
        workflow = ChatWorkflow(memory, agents, directory / "checkpoints.sqlite3")
        stack.push_async_callback(workflow.close)
        await workflow.start()
        # Each evaluation runs in a separate worker process. Bind the existing routes.
        api._workflow, api._memory, api._runtime, api._tool_manager = workflow, memory, agents, manager
        endpoint = await stack.enter_async_context(serve_http(api.app))
        http = await stack.enter_async_context(httpx.AsyncClient(base_url=endpoint, timeout=300))
        yield http, workflow, {"redis_prefix": prefix, "chroma_database": database,
            "http_endpoint": endpoint, "model": cfg["model"], "system_call_limit": call_limit,
            "turn_llm_budget": agents.turn_llm_budget,
            "policy": environment.policy, "tools": sorted(manager.tools)}
        if workflow._background:
            await asyncio.gather(*list(workflow._background))


@asynccontextmanager
async def serve_http(app):
    # Components have already been initialized with this task's isolated configuration.
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app, lifespan="off", log_level="warning"))
    task = asyncio.create_task(server.serve(sockets=[listener]))
    try:
        async with asyncio.timeout(15):
            while not server.started:
                if task.done():
                    await task
                    raise RuntimeError("HTTP server exited before startup")
                await asyncio.sleep(0.05)
        yield f"http://127.0.0.1:{listener.getsockname()[1]}"
    finally:
        server.should_exit = True
        try:
            await asyncio.wait_for(task, timeout=10)
        finally:
            listener.close()
